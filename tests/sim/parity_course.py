"""The bots of the parity guard that walk: along a floor, up and down stairs, off a ledge, up a ladder and into steps.

All routes lie on one course, and every `Route` is one episode of level 0's environment and one round of the worlds of
levels 1 and 2, so each level compiles one world for all of these rules. Level 1's scripted opponents and level 2's
defenders walk the same routes in more rounds of the same worlds.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh, load_collision_mesh
from mapgen.sim import level0env
from mapgen.sim.ground import snap_to_ground
from mapgen.sim.inferlinks import with_inferred_walk_links
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level1env import Action, no_action
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, visibility_matrix, with_water
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world
from tests.sim.parity_world import EDGE, LADDER_EDGE, PLATEAU, STAIR_TOP, STEP_RISE, STEP_RUN, Point, Trace
from tests.sim.test_hull_clip import SPACING, _box_mesh

COLUMNS, ROWS = 3, 8  # as many areas as a region of level 0 holds
STEPS = 80
# How high the first two columns stand in each row (a column is a line of areas along y); the other rows are floor.
LADDER_ROW, CLIFF_ROW, STAIR_ROW, STEP_ROW, WALL_ROW = 0, 2, 4, 5, 6
LOW_STEP, HIGH_STEP = 18.0, 19.0  # the engine walks up a step of 18 units
TOPS: Final = {
    LADDER_ROW: PLATEAU,
    CLIFF_ROW: PLATEAU,
    STAIR_ROW: STAIR_TOP,
    STEP_ROW: LOW_STEP,
    WALL_ROW: HIGH_STEP,
}


# How deep the water is over the first columns of two rows of floor: above the knee, and to the waist.
WATER: Final = {1: 20.0, 3: 50.0}


# Where the bots stand that do not walk, behind walls.
CORNER: Point = ((COLUMNS - 1) * SPACING, (ROWS - 1) * SPACING, 0.0)


TREAD = 48.0
# How far along the walk the enemy stands that is in its way.
IN_THE_WAY = 76.0


class Route(NamedTuple):
    """One walk. The walker owns its view and keeps it along the walk or, with `across`, at a right angle to it. (A
    scripted opponent of level 1 and a bot of level 2 turn their own view along the walk.) `enemy`: where the walker's
    enemy stands, else out of the way."""

    start: Point
    goal: Point
    across: bool = False
    enemy: Point | None = None


def _up(row: int) -> Route:
    """From the floor to the raised end of `row`."""
    return Route((2 * SPACING, row * SPACING, 0.0), (SPACING, row * SPACING, TOPS[row]))


ROUTES: Final[dict[str, Route]] = {
    "flat": Route((2 * SPACING, 0.0, 0.0), (2 * SPACING, 2 * SPACING, 0.0)),
    "across": Route((2 * SPACING, 0.0, 0.0), (2 * SPACING, 2 * SPACING, 0.0), across=True),
    "blocked": Route((2 * SPACING, 0.0, 0.0), (2 * SPACING, 2 * SPACING, 0.0), enemy=(2 * SPACING, IN_THE_WAY, 0.0)),
    "stairs_up": _up(STAIR_ROW),
    # From the tread of the stairs that is at the middle of the raised area.
    "stairs_down": Route((SPACING, STAIR_ROW * SPACING, TREAD), _up(STAIR_ROW).start),
    # The case `drop_drift` plays on a map of its own, where no walker owns its view. Here the learners of levels 0 and
    # 1 own theirs and look ahead, so they steer back to the goal in the air by the slower backward speed and land
    # further past it than a scripted bot, which steers back at full speed.
    "drop": Route((SPACING, CLIFF_ROW * SPACING, PLATEAU), (2 * SPACING, CLIFF_ROW * SPACING, 0.0)),
    "ladder": _up(LADDER_ROW),
    "ladder_aside": _up(LADDER_ROW)._replace(across=True),
    "low_step": _up(STEP_ROW),
    "high_step": _up(WALL_ROW),
    "wade": Route((0.0, SPACING, 0.0), (2 * SPACING, SPACING, 0.0)),
    "deep_wade": Route((0.0, 3 * SPACING, 0.0), (2 * SPACING, 3 * SPACING, 0.0)),
}


@dataclass(frozen=True, eq=False)  # a plan is a key of the caches
class Course:
    """A map and the walks on it, `steps` steps each. The bots that do not walk stand at `corner`, in the last area."""

    name: str
    build: Callable[[], RegionSource]
    routes: dict[str, Route]
    corner: Point
    steps: int

    def starts(self) -> list[Point]:
        return [route.start for route in self.routes.values()]

    def goals(self) -> list[Point]:
        return [route.goal for route in self.routes.values()]

    def enemies(self) -> list[Point]:
        """Where the enemy of each walker stands."""
        return [route.enemy or self.corner for route in self.routes.values()]

    def met(self) -> np.ndarray[Any, Any]:
        """Which walkers meet their enemy. Nobody dies there."""
        return np.asarray([route.enemy is not None for route in self.routes.values()])

    def across(self) -> np.ndarray[Any, Any]:
        return np.asarray([route.across for route in self.routes.values()])

    def areas(self, points: list[Point]) -> np.ndarray[Any, Any]:
        """The ids of the areas nearest `points`."""
        return np.asarray([world.nearest_area(self.build(), point) for point in points], np.int32)

    def headings(self) -> np.ndarray[Any, Any]:
        """The yaw of each walker, degrees: along its walk, or at a right angle to it."""
        way = np.asarray(self.goals())[:, :2] - np.asarray(self.starts())[:, :2]
        return np.degrees(np.arctan2(way[:, 1], way[:, 0])) + 90.0 * self.across()


def _square(centre: Point, half: float) -> tuple[Point, Point, Point, Point]:
    """The corners of a level square area."""
    x, y, z = centre
    return (x - half, y - half, z), (x + half, y - half, z), (x + half, y + half, z), (x - half, y + half, z)


@functools.cache
def course() -> RegionSource:
    """The map of all routes: `COLUMNS` x `ROWS` areas, with the raised rows of `TOPS`."""
    half, far = SPACING / 2, ROWS * SPACING + 100.0
    areas = []
    for i, (x, y) in enumerate(itertools.product(range(COLUMNS), range(ROWS))):
        cx, cy, z = x * SPACING, y * SPACING, TOPS.get(y, 0.0) if x < 2 else 0.0
        areas.append(SimArea(i, (cx, cy, z), 0, _square((cx, cy, z), half), None))
    edges = []
    for x, y in itertools.product(range(COLUMNS), range(ROWS)):
        for dx, dy in ((1, 0), (0, 1)):
            # The raised rows are reached from the floor only.
            if x + dx < COLUMNS and y + dy < ROWS and not (dy and x < 2):
                a, b = x * ROWS + y, (x + dx) * ROWS + y + dy
                kind = "ladder" if (x, y, dx) == (1, LADDER_ROW, 1) else "walk"
                edges += [SimEdge(a, b, SPACING, 1.0, kind), SimEdge(b, a, SPACING, 1.0, kind)]
    ids = [a.id for a in areas]
    visible = visibility_matrix(ids, {i: [i] for i in ids})
    nav = SimMap("parity_course", None, tuple(areas), tuple(edges), visible, ())
    boxes: list[tuple[float, ...]] = [(-200.0, -200.0, -20.0, far, far, 0.0)]
    for row, top in TOPS.items():
        low, high = (-200.0 if row == 0 else row * SPACING - half), row * SPACING + half
        end = LADDER_EDGE if row == LADDER_ROW else EDGE
        if row == STAIR_ROW:
            count = round(top / STEP_RISE)
            end = EDGE - (count - 1) * STEP_RUN
            boxes += [
                (-200.0, low, 0.0, EDGE - (m - 1) * STEP_RUN, high, m * STEP_RISE) for m in range(1, count)
            ]  # fmt: skip
        boxes.append((-200.0, low, 0.0, end, high, top))
    # Walls around the far corner, where the enemies stand: they see nobody.
    x, y = CORNER[0] - half, CORNER[1] - half
    boxes += [
        (x - 8.0, y - 8.0, 0.0, x, far, PLATEAU + 100.0),
        (x - 8.0, y - 8.0, 0.0, far, y, PLATEAU + 100.0),
    ]
    # A second of wading ends in the water. The dry walks of the last column are out of it.
    shore = 1.75 * SPACING
    water = [((-half, y * SPACING - half, -20.0), (shore, y * SPACING + half, depth)) for y, depth in WATER.items()]
    return RegionSource(with_water(replace(nav, ray_visibility=nav.visibility), water), _box_mesh(boxes))


NAMES: Final = tuple(ROUTES)
# The compiled map with one lane for each kind of brush (`tests/fixtures/src/build_collision_rules.py`).
RULES_MAP: Final = Path(__file__).parents[1] / "fixtures" / "collision_rules" / "collision_rules.bsp"
LANE, SHORT, DOORS, CLIPS, TOGGLES = 256.0, 96.0, 224.0, 336.0, -192.0


def _lane(index: int, y: float) -> Route:
    """Through the wall in lane `index` of the row at `y`: 64 units thick, in the middle of the walk."""
    x = -768.0 + LANE * index
    return Route((x - SHORT, y, 0.0), (x + SHORT, y, 0.0))


GRATE_TOP = 64.0
GRATE_X, SEAM_X, FREE_Y = -864.0, -384.0, -32.0
TERRAIN_X, TALL_X = -112.0, -224.0
LANES: Final[dict[str, Route]] = {
    "door_closed": _lane(0, DOORS),
    "door_starts_open": _lane(1, DOORS),
    "breakable": _lane(3, DOORS),
    "glass": _lane(4, DOORS),
    "fence": _lane(5, DOORS),
    "wall_toggle": Route((-768.0, 280.0, 0.0), (-768.0, 400.0, 0.0)),
    "wall_toggle_unseen": _lane(4, TOGGLES),
    "clip_vphysics": _lane(1, CLIPS),
    "player_clip": _lane(2, CLIPS),
    # Over a floor of planks with gaps between them, and over a seam that the nav mesh does not join.
    "planks": Route((GRATE_X, FREE_Y, GRATE_TOP), (GRATE_X + 2 * SPACING, FREE_Y, GRATE_TOP)),
    "seam": Route((SEAM_X, FREE_Y, 0.0), (SEAM_X + SPACING, FREE_Y, 0.0)),
    # A wall taller than the hull field, and upright terrain, which is one sheet of faces.
    "tall_wall": Route((SEAM_X + SPACING, FREE_Y, 0.0), (TERRAIN_X - SPACING / 2, FREE_Y, 0.0)),
    "terrain_wall": Route((TERRAIN_X - SPACING / 2, FREE_Y, 0.0), (TERRAIN_X + SPACING / 2, FREE_Y, 0.0)),
    # A wall across the lane at 37 degrees to it: a walker who slides along it gets past its end.
    "slanted_wall": Route((200.0, FREE_Y, 0.0), (392.0, FREE_Y, 0.0)),
}
LANES_CORNER: Point = (900.0, 440.0, 0.0)


def _joined(mesh: CollisionMesh, more: CollisionMesh) -> CollisionMesh:
    """Both meshes in one, with their marks."""

    def marks(name: str) -> np.ndarray[Any, Any]:
        return np.concatenate([getattr(mesh, name), getattr(more, name)])

    names = ("clip_faces", "sheet_faces", "no_floor_faces", "glass_faces", "grate_faces", "pane_faces")
    return CollisionMesh(
        np.concatenate([mesh.vertices, more.vertices]),
        np.concatenate([mesh.faces, more.faces + len(mesh.vertices)]),
        **{name: marks(name) for name in names},
    )


def _fence() -> CollisionMesh:
    """A brush of grate contents in the middle of the lane `fence`."""
    x, y = _lane(5, DOORS).start[0] + SHORT, DOORS
    box = _box_mesh([(x - 32.0, y - 60.0, 0.0, x + 32.0, y + 60.0, 128.0)])
    return CollisionMesh(box.vertices, box.faces, grate_faces=np.ones(len(box.faces), np.bool_))


def _terrain_wall() -> CollisionMesh:
    """An upright sheet across the lane `terrain_wall`."""
    low, high = FREE_Y - 60.0, FREE_Y + 60.0
    corners = [(TERRAIN_X, y, z) for y, z in ((low, 0.0), (high, 0.0), (high, 200.0), (low, 200.0))]
    return CollisionMesh(np.asarray(corners), np.asarray([(0, 1, 2), (0, 2, 3)]), sheet_faces=np.ones(2, np.bool_))


def _slanted_wall() -> CollisionMesh:
    """A wall 125 units long in the middle of the lane `slanted_wall`, turned by 37 degrees."""
    box = _box_mesh([(-62.5, -8.0, 0.0, 62.5, 8.0, 128.0)])
    turn = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    return CollisionMesh(box.vertices @ turn.T + np.array([304.0, FREE_Y - 6.0, 0.0]), box.faces)


# The door of the lane `door_closed`: a player who walks into it opens it.
DOOR: Final = SimDoor(1, "door", (-800.0, 192.0, 0.0), (-736.0, 256.0, 128.0), "touch", False, True, ())


@functools.cache
def lanes() -> RegionSource:
    """The lanes of `RULES_MAP`, built with the functions that build every map: the collision mesh, the ground under
    the areas, the links between areas that touch, and the sight of the areas."""
    x, y = LANES_CORNER[0] - 60.0, LANES_CORNER[1] - 60.0
    planks = [(GRATE_X + SPACING / 2 + k * 16.0, FREE_Y - 40.0, GRATE_TOP - 8.0) for k in range(round(SPACING / 16.0))]
    more: list[tuple[float, ...]] = [
        (GRATE_X - 40.0, FREE_Y - 40.0, 0.0, GRATE_X + SPACING / 2, FREE_Y + 40.0, GRATE_TOP),
        *((left, near, low, left + 8.0, near + 80.0, GRATE_TOP) for left, near, low in planks),
        (GRATE_X + 1.5 * SPACING, FREE_Y - 40.0, 0.0, GRATE_X + 2.5 * SPACING, FREE_Y + 40.0, GRATE_TOP),
        (TALL_X - 8.0, FREE_Y - 60.0, 0.0, TALL_X + 8.0, FREE_Y + 60.0, 3000.0),
        (x - 8.0, y - 8.0, 0.0, x, 512.0, 256.0),
        (x - 8.0, y - 8.0, 0.0, 1024.0, y, 256.0),
    ]
    mesh = _joined(
        load_collision_mesh(RULES_MAP, player_clip=True),
        _joined(_joined(_joined(_box_mesh(more), _slanted_wall()), _terrain_wall()), _fence()),
    )
    # Each lane has an area at both ends. The lanes hang together in one line, so no walk leads around a wall.
    points: list[tuple[Point, float]] = []
    pairs: list[tuple[int, int]] = []
    for name, route in LANES.items():
        half = 14.0 if name == "wall_toggle" else 32.0
        first = len(points)
        if name in ("tall_wall", "terrain_wall"):  # from the area where the lane before it ends
            points.append((route.goal, half))
            pairs.append((first - 1, first))
            continue
        points += [(route.start, half), (route.goal, half)]
        if name == "planks":
            points[first:] = [(route.start, SPACING / 2), (route.goal, SPACING / 2)]
            middle = (GRATE_X + SPACING, FREE_Y, GRATE_TOP)
            points.append((middle, SPACING / 2))
            pairs += [(first, first + 2), (first + 2, first + 1)]
        elif name == "seam":
            # 20 units between the two areas, and no link.
            points[first:] = [(route.start, SPACING / 2 - 10.0), (route.goal, SPACING / 2 - 10.0)]
        else:
            pairs.append((first, first + 1))
        if first:
            pairs.append((first - 1, first))
    pairs.append((len(points) - 1, len(points)))
    points.append((LANES_CORNER, 32.0))
    areas = tuple(
        SimArea(
            i,
            point,
            0,
            _square(point, h),
            None,
        )
        for i, (point, h) in enumerate(points)
    )
    edges = [SimEdge(a, b, SPACING, 1.0, "walk") for pair in pairs for a, b in (pair, pair[::-1])]
    ids = [area.id for area in areas]
    nav = SimMap("parity_lanes", None, areas, tuple(edges), visibility_matrix(ids, {i: [i] for i in ids}), ())
    nav = replace(nav, doors=(DOOR,))
    grounded, _ = snap_to_ground(nav, mesh)
    linked = with_inferred_walk_links(grounded, mesh)
    return RegionSource(linked.with_ray_visibility(mesh), mesh)


MOVES: Final = Course("moves", course, ROUTES, CORNER, STEPS)
WALLS: Final = Course("walls", lanes, LANES, LANES_CORNER, 48)
COURSES: Final = {plan.name: plan for plan in (MOVES, WALLS)}


def from_first_move(name: str, start: Point, trace: Trace) -> Trace:
    """`trace` from the first step that moves the walker: an order of level 1 or 2 takes a step to reach level 0, which
    is a rule of its own."""
    moved = np.linalg.norm(trace.positions - np.asarray(start), axis=1) > 0.5
    assert moved.any(), f"{name}: the walker never moved"
    first = int(np.argmax(moved))
    assert first <= 2, f"{name}: the walker stood still for {first} steps"
    return Trace(trace.positions[first:], trace.lost[first:])


def _traces(plan: Course, positions: Any, lost: Any) -> dict[str, Trace]:
    """The walk of each route (steps x routes)."""
    places, health = np.asarray(positions), np.asarray(lost)
    return {
        name: from_first_move(name, route.start, Trace(places[:, k], health[:, k]))
        for k, (name, route) in enumerate(plan.routes.items())
    }


@functools.cache
def level0(plan: Course) -> dict[str, Trace]:
    """The learners of level 0's environment, each with its target parked out of the way."""
    count, source = len(plan.routes), plan.build()
    config = level0env.Level0Config(
        batch=count,
        episode_seconds=plan.steps * world.TICK + 2.0,
        falling=True,
        bot_collision=True,
        ladder_training=True,
        knob_ranges=world.GUN_NO_ERROR,
        region_sources={source.sim.map_name: source},
        region_count=1,
        region_radius=world.WHOLE_MAP,
        held_out=(),
    )
    state, first = level0env.reset(jax.random.key(3), config)
    # A bot mounts a ladder only when its route takes it to the area across it, so the learner's route runs from the
    # area of the start to the area of the goal, as the order of level 1's learner does.
    route = np.tile(np.asarray(plan.goals(), np.float32)[:, None], (1, state.route.shape[1], 1))
    route[:, 0] = plan.starts()
    lengths = np.linalg.norm(np.diff(route, axis=1), axis=2)
    arc = np.concatenate([np.zeros((count, 1)), np.cumsum(lengths, axis=1)], axis=1).astype(np.float32)
    yaw = jnp.broadcast_to(jnp.asarray(plan.headings(), jnp.float32)[:, None], state.motors.yaw.shape)
    state = state._replace(
        motors=state.motors._replace(
            position=state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(plan.starts(), jnp.float32)),
            yaw=yaw,
            reaction_time=jnp.full(yaw.shape, plan.steps * world.TICK + 1.0, jnp.float32),
        ),
        route=jnp.asarray(route),
        route_arc=jnp.asarray(arc),
    )

    met, enemies = jnp.asarray(plan.met())[:, None], jnp.asarray(plan.enemies(), jnp.float32)

    def walk(now: tuple[Any, Any], key: Any) -> tuple[Any, Any]:
        places = now[0].motors.position
        places = places.at[:, level0env.TARGET].set(jnp.where(met, enemies, places[:, level0env.TARGET]))
        now = now[0]._replace(motors=now[0].motors._replace(position=places)), now[1]
        action = level0env.walking_policy(now[1], key)
        action = action._replace(move_point=jnp.asarray(plan.goals(), jnp.float32), view_change=jnp.zeros((count, 2)))
        result = level0env.step(now[0], action)
        after = result.state
        me = after.motors.position[:, level0env.LEARNER], after.fall_lost[:, level0env.LEARNER]
        return (after, result.observation), me

    keys = jax.random.split(jax.random.key(0), plan.steps)
    _, (positions, lost) = jax.jit(lambda now: jax.lax.scan(walk, now, keys))((state, first))
    return _traces(plan, positions, lost)


def _walker(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """The scripted level 0, which keeps its view where it is."""
    intents, carry = scripted_level0(params, carry, own, order)
    return intents._replace(view_change=jnp.zeros(2, jnp.float32)), carry


def _put(plan: Course, env: Any, walkers: np.ndarray[Any, Any]) -> None:
    """Put the bot `walkers` of each round (rounds) at the start of its route, and every other bot in the far corner."""
    batch, rounds = env.batch, np.arange(len(walkers))
    places = np.broadcast_to(np.asarray(plan.corner, np.float32), np.asarray(batch.state["positions"]).shape).copy()
    halves = len(walkers) // len(plan.routes)
    places[rounds, walkers] = np.tile(np.asarray(plan.starts(), np.float32), (halves, 1))
    places[rounds, 1 - walkers] = np.tile(np.asarray(plan.enemies(), np.float32), (halves, 1))
    batch.state["positions"], batch.state["shot_from"] = places, places.copy()
    batch.state["area_index"] = np.asarray(batch.area_at(jnp.asarray(places)))
    # A bot's walk ended where it stands: a walk to the area it was spawned in would else be over already.
    batch.state["goal"] = batch.state["area_index"].copy()


def _walk(plan: Course, env: Any, step: Any) -> tuple[dict[str, Trace], dict[str, Trace]]:
    """What the first bot does in the first half of the rounds, and the second bot in the other half."""
    half = len(plan.routes)
    walkers = np.repeat([0, 1], half)
    _put(plan, env, walkers)
    positions, lost = [], []
    safe = np.flatnonzero(np.tile(plan.met(), 2))
    for _ in range(plan.steps):
        health = np.asarray(env.batch.state["health"]).copy()
        health[safe] = world.UNKILLABLE
        env.batch.state["health"] = health
        # The enemy in the way stands still, as at level 0. A bot without an order walks to the centre of its area.
        places = np.asarray(env.batch.state["positions"]).copy()
        places[safe, 1 - walkers[safe]] = np.tile(np.asarray(plan.enemies(), np.float32), (2, 1))[safe]
        env.batch.state["positions"] = places
        step()
        rows = np.arange(2 * half), walkers
        positions.append(np.asarray(env.batch.positions)[rows].copy())
        lost.append(100.0 - np.asarray(env.batch.state["health"])[rows])
    ours = _traces(plan, [p[:half] for p in positions], [x[:half] for x in lost])
    theirs = _traces(plan, [p[half:] for p in positions], [x[half:] for x in lost])
    return ours, theirs


def _look_along(plan: Course, env: Any) -> None:
    """Turn the view of every learner of level 1's world along its walk (or across it)."""
    hook, own = env.batch.hooks[0], env.batch.hook_state[0]
    tree = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
    yaw = np.asarray(tree["motor"].yaw).copy()
    yaw[: len(plan.routes), 0] = plan.headings()
    tree["motor"] = tree["motor"]._replace(yaw=yaw)
    own.update(dict(zip(hook._names, jax.tree.leaves(tree), strict=True)))
    # Without a view of the last tick, the first one would turn every learner to look along x.
    view = np.asarray(env.batch.state["view"]).copy()
    view[: len(plan.routes), 0] = np.stack([plan.headings(), np.zeros(len(plan.routes))], axis=-1)
    env.batch.state["view"] = view


@functools.cache
def level1(plan: Course) -> tuple[dict[str, Trace], dict[str, Trace]]:
    """Level 1's learners under `_walker` and its scripted opponents, each under a `MOVE_TO` goal. The opponents play in
    a world with no level 0 plugged in: a plugged one plays the opponents that take goals too, as a second learner."""
    from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL  # noqa: PLC0415

    half, goals = len(plan.routes), plan.areas(plan.goals())
    base = no_action(1)

    def go(walk: slice) -> Action:
        kinds, areas = np.full((2 * half, 1), NO_GOAL, np.int32), np.full((2 * half, 1), -1, np.int32)
        kinds[walk, 0], areas[walk, 0] = MOVE_TO, goals
        return Action(
            jnp.asarray(kinds),
            jnp.asarray(areas),
            jnp.broadcast_to(base.point, (2 * half, *base.point.shape)),
            jnp.broadcast_to(base.waypoints, (2 * half, *base.waypoints.shape)),
        )

    ours, theirs = go(slice(half)), go(slice(half, None))

    def walk(**plug: Any) -> tuple[dict[str, Trace], dict[str, Trace]]:
        env = world.level1_env(plan.build(), plan.starts()[0], _walker, rounds=2 * half, opponents="goals", **plug)
        _look_along(plan, env)
        return _walk(plan, env, lambda: env.step(ours, theirs))

    return walk()[0], walk(combat=False)[1]


@functools.cache
def level2(plan: Course) -> tuple[dict[str, Trace], dict[str, Trace]]:
    """Level 2's attackers and its defenders, each ordered to its goal area by its commander."""
    from mapgen.sim.level2env import no_orders  # noqa: PLC0415
    from mapgen.sim.ordercontract import GOAL_TAKE  # noqa: PLC0415

    half, goals = len(plan.routes), plan.areas(plan.goals())
    env = world.level2_env(
        plan.build(),
        plan.starts()[0],
        plan.corner,
        walks=False,
        zone=goals.tolist(),
        rounds=2 * half,
        opponent_commanded=True,
    )
    idle = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (2 * half, 1)).copy(), no_orders(1))
    for side, rows in (("attack", slice(half)), ("defend", slice(half, None))):
        area, kind, urgency = idle.area.copy(), idle.goal_kind.copy(), idle.urgency.copy()
        area[rows, 0], kind[rows], urgency[rows] = goals, GOAL_TAKE, 1.0
        env.set_orders(idle._replace(area=area, goal_kind=kind, urgency=urgency), side=side)
    return _walk(plan, env, env.tick)


def of(level: str, course: str = "moves") -> dict[str, Trace]:
    """The walks of `level` ("level0", "level1", "level1_opponent", "level2" or "level2_defender") on `course`."""
    plan = COURSES[course]
    if level == "level0":
        return level0(plan)
    return (level1 if level.startswith("level1") else level2)(plan)[level.endswith(("opponent", "defender"))]


# The steps in which a walker with nothing in its way ends the longest lane.
CROSSED = 12


def progress(level: str, lane: str) -> float:
    """How far along its lane the walker of `level` is when a walker with nothing in its way ends it. (After a while a
    bot that walks into a wall steps aside, as a rule of its own.)"""
    start, goal = (np.asarray(point) for point in LANES[lane][:2])
    gone = of(level, WALLS.name)[lane].positions[CROSSED - 1] - start
    return float(gone @ (goal - start) / np.linalg.norm(goal - start))


# From the start of the lane `tall_wall` to the wall.
TO_TALL_WALL: Final = TALL_X - 8.0 - LANES["tall_wall"].start[0]


def farthest(level: str, lane: str, steps: int) -> float:
    """How far along its lane the walker of `level` gets in `steps` steps."""
    start, goal = (np.asarray(point) for point in LANES[lane][:2])
    walked = of(level, WALLS.name)[lane].positions[:steps] - start
    return float((walked @ (goal - start)).max() / np.linalg.norm(goal - start))


def door_steps(level: str) -> float:
    """The steps until the walker of `level` stands behind the door that it opens."""
    past = of(level, WALLS.name)["door_closed"].positions[:, 0] > DOOR.maxs[0] + 16.0
    assert past.any(), "the walker does not get through the door"
    return float(np.argmax(past))


@functools.cache
def _seen(level: str) -> int:
    sight = {"level0": world.sight_level0, "level1": world.sight_level1, "level2": world.sight_level2}[level]
    return int(sight(lanes(), [route[:2] for route in LANES.values()]))


def seen(level: str, lane: str) -> bool:
    """Whether a standing bot of `level` at one end of the lane sees one at the other end."""
    return bool(_seen(level) >> tuple(LANES).index(lane) & 1)
