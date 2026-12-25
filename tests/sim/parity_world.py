"""One fixed situation, played in each simulator world: level 0's environment, level 1's world (`JaxBatch` with
`Level0Hook`) and level 2's world (`Level2Env`). Each `run_*` function returns the same `Trace`, so a test can compare
what the three worlds do with the same map, start and goal.

The map is built in code: a yard of nav areas on a collision mesh with a plateau, steps and, on request, a ladder."""

from __future__ import annotations

import contextlib
import functools
import itertools
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import BrushPlanes, CollisionMesh
from mapgen.sim import explosives, foliage, hullfield, level0env, level0guns, level0weapons
from mapgen.sim import sight as sightrule
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS, DUST_ROWS, ExplosiveFeatures, dust_of, ticks
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import PAD, HullField, mesh_triangles
from mapgen.sim.jaxguns import gun_state, gun_tables
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxskills import NO_GOAL
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0hook import Level0Hook, Level0Switches, scripted_level0
from mapgen.sim.level0recoil import kick_before_shot, kick_between
from mapgen.sim.level0tables import _field_with_doors, region_world
from mapgen.sim.level1env import LEARNER_TEAM, Action, Level0Plug, Level1Config, Level1Env, knobs_at, no_action
from mapgen.sim.level1env import sample_episode as sample_level1
from mapgen.sim.level1order import UTILITY_KINDS
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, visibility_matrix, with_water
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.policy import DECISION_STEP
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region, RegionSource
from mapgen.sim.settings import DEFAULT_KNOBS, OWNER_SERVER, Concealment, Darkness, GameSettings, PositionNoise
from mapgen.sim.speedfactors import after_hit
from tests.sim.support import on_the_games_server
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh

TICK = 0.1  # a decision step: level 0's step and level 1's
PLATEAU = 250.0
STAIR_TOP = 64.0
STEP_RISE = 16.0
STEP_RUN = 24.0
# The plateau (the first two columns of the yard) ends here; the ladder case ends it earlier, so the ladder hangs.
EDGE = 1.5 * SPACING
LADDER_EDGE = 120.0
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Trace:
    """What one world did over a situation: the learner's position after each step (steps x 3), the health it
    had lost by then (steps) and, from a plain walk, the yaw it looked at (steps) and
    how far its view is off its aim (steps x 2, yaw and pitch)."""

    positions: np.ndarray[Any, Any]
    lost: np.ndarray[Any, Any]
    yaws: np.ndarray[Any, Any] | None = None
    punch: np.ndarray[Any, Any] | None = None

    def walked(self, start: Point) -> float:
        """The flat distance from `start` to the last position."""
        return float(np.linalg.norm(self.positions[-1, :2] - np.asarray(start[:2])))

    def height(self) -> float:
        return float(self.positions[-1, 2])


class Gait(NamedTuple):
    """How a bot is told to walk: its speed, for how many seconds it is told to lie down, whether it holds the
    trigger, whether it has its sights up, whether it presses crouch at once, after a sprint of `SPRINTED` seconds and
    with the slide switch on, and whether it holds `RELOADED` nearly empty and asks for a reload all the time. `slowed`
    is the speed factor that a bullet hit left it at the start."""

    speed: float
    prone_for: float = 0.0
    fire: bool = False
    sights: bool = False
    slide: bool = False
    reload: bool = False
    slowed: float = 1.0

    def fields(self, now: Any) -> dict[str, Any]:
        """The intent fields of one bot `now` seconds after its walk began."""
        walks = jnp.asarray(now, jnp.float32) > -TICK / 2
        return {
            "speed": jnp.float32(self.speed),
            "prone": walks & (jnp.asarray(now, jnp.float32) < self.prone_for - TICK / 2),
            "fire": walks & self.fire,
            **({"sights": jnp.bool_(True)} if self.sights else {}),
            "crouch": walks & self.slide,
            "reload": walks & self.reload,
        }


class Habits(NamedTuple):
    """What a bot that `follows` its order, or `owns_view` too, does beside it. This is the carry of its level 0, so it
    is data of the compiled tick and no constant: worlds of one shape whose bots have other habits share one program.
    Build it with `habits`."""

    gait: Gait  # how it walks, when `gaited`
    gaited: Any
    trigger: Any  # for how many more steps it holds the trigger, and never reloads; -1: as the order says
    stance: Any  # 0 stands, 1 crouches, 2 lies; -1: as the order says
    sights: Any  # it asks for its sights, in a world that has them
    levels: Any  # it turns its pitch back to 0, when it `owns_view`; else it asks for no turn
    blind: Any  # it aims at nothing: a bot holds its view still while it reacts to a new target
    highest: Any  # the most degrees that the view it was given pointed up, and down
    lowest: Any


# A trigger held for longer than any case plays.
HELD = 1_000_000


def habits(
    *,
    gait: Gait | None = None,
    trigger: int = -1,
    stance: int = -1,
    sights: bool = False,
    levels: bool = False,
    blind: bool = False,
) -> Habits:
    walk = Gait(RUN_SPEED) if gait is None else gait
    leaves: list[Any] = [np.asarray(v, np.bool_ if isinstance(v, bool) else np.float32) for v in walk]
    return Habits(
        Gait(*leaves),
        np.bool_(gait is not None),
        np.int32(trigger),
        np.int32(stance),
        np.bool_(sights or walk.sights),
        np.bool_(levels),
        np.bool_(blind),
        np.float32(-90.0),
        np.float32(-90.0),
    )


def follows(params: Any, carry: Habits, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that does what its order says, but for its `Habits`, and leaves its view to the motor."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params
    intents = to_intents(order)
    changes: dict[str, Any] = {}

    def put(on: Any, **fields: Any) -> None:
        for name, value in fields.items():
            # A field that the order does not have asks for nothing.
            old = changes.get(name, getattr(intents, name))
            changes[name] = jnp.where(on, value, False if old is None else old)

    # The clock reads one step at the first intent, and the bot gets its order to walk one step after that.
    put(carry.gaited, **carry.gait._replace(sights=False).fields(own.now - 2 * TICK))
    # Level 1's order asks for a reload where level 0's does not, and a gun that reloads fires nothing.
    put(carry.trigger >= 0, fire=carry.trigger > 0, reload=False)
    put(carry.stance >= 0, crouch=carry.stance == 1, prone=carry.stance == 2)
    put(carry.blind, aim_at=jnp.int32(-1), has_aim_point=False)
    if intents.sights is not None:
        put(carry.sights, sights=True)
    return intents._replace(**changes), carry._replace(
        trigger=jnp.where(carry.trigger > 0, carry.trigger - 1, carry.trigger),
        highest=jnp.maximum(carry.highest, own.view[1]),
        lowest=jnp.maximum(carry.lowest, -own.view[1]),
    )


def owns_view(params: Any, carry: Habits, own: Any, order: Any) -> tuple[Any, Any]:
    """`follows` for a bot that turns its view itself. Whether it does is part of the program: a motor without a turn
    to make turns the view by its own rule."""
    intents, after = follows(params, carry, own, order)
    turn = jnp.stack([jnp.float32(0.0), jnp.where(carry.levels, -own.view[1], 0.0)])
    return intents._replace(view_change=turn), after


# Long enough for a slide. The yard has no room to run it.
SPRINTED = 1.5

# A gun whose reload lasts longer than any walk of a reloading bot.
RELOADED = Gun(cycle=0.1, magazine=30, spares=3, chamber=False, tactical=4.0, empty=4.0)

# A ceiling that only a prone body passes, over this stretch of the walk along +y from the ground's first column.
ROOF = (24.0, 90.0)
ROOF_HEIGHT = 40.0


@functools.cache
def yard(
    top: float = PLATEAU,
    *,
    ladder: bool = False,
    platform: bool = False,
    stairs: bool = False,
    sees: bool = False,
    roof: bool = False,
) -> RegionSource:
    """A `SIDE` x `SIDE` yard whose first two columns stand on a plateau `top` high. The plateau meets the ground
    with a drop; with `stairs` a flight of steps joins them instead; with `ladder` a ladder link joins them and the
    plateau ends short of it, or with `platform` at it, as at a ladder of a real map."""
    half = SPACING / 2
    areas, edges = [], []
    for i, (x, y) in enumerate(itertools.product(range(SIDE), range(SIDE))):
        cx, cy, z = x * SPACING, y * SPACING, top if x < 2 else 0.0
        corners = (
            (cx - half, cy - half, z),
            (cx + half, cy - half, z),
            (cx + half, cy + half, z),
            (cx - half, cy + half, z),
        )
        areas.append(SimArea(i, (cx, cy, z), 0, corners, None))
    for x, y in itertools.product(range(SIDE), range(SIDE)):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < SIDE and y + dy < SIDE:
                a, b = x * SIDE + y, (x + dx) * SIDE + y + dy
                kind = "ladder" if ladder and (x, y) == (1, 0) and dx == 1 else "walk"
                edges += [SimEdge(a, b, SPACING, 1.0, kind), SimEdge(b, a, SPACING, 1.0, kind)]
    # No area sees another, unless asked: the opponent never sees, and so never shoots, the learner.
    everyone = {a.id: [b.id for b in areas] if sees else [a.id] for a in areas}
    nav = SimMap(
        "parity_coop", None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ()
    )
    far = SIDE * SPACING + 100.0
    boxes: list[tuple[float, ...]] = [(-200.0, -200.0, -20.0, far, far, 0.0)]
    plateau_end = LADDER_EDGE if ladder and not platform else EDGE
    if stairs:
        count = round(top / STEP_RISE)
        plateau_end = EDGE - (count - 1) * STEP_RUN
        # Step m is m * STEP_RISE high and reaches STEP_RUN further out than step m + 1.
        boxes += [(-200.0, -200.0, 0.0, EDGE - (m - 1) * STEP_RUN, far, m * STEP_RISE) for m in range(1, count)]
    boxes.append((-200.0, -200.0, 0.0, plateau_end, far, top))
    if roof:
        boxes.append((EDGE, ROOF[0], ROOF_HEIGHT, far, ROOF[1], ROOF_HEIGHT + 20.0))
    if not sees:
        # Walls around the far corner, where the enemy stands: the sight of a world without the area matrix (level
        # 2's eye line alone) does not see the learner through them either.
        corner = (SIDE - 1.5) * SPACING
        boxes += [
            (corner - 8.0, corner - 8.0, 0.0, corner, far, top + 100.0),
            (corner - 8.0, corner - 8.0, 0.0, far, corner, top + 100.0),
        ]
    return RegionSource(replace(nav, ray_visibility=nav.visibility), _box_mesh(boxes))


# A ledge that a jump reaches and a walk does not.
LEDGE = 44.0
# The hull is half this far (units) from its middle to its side.
HALF_BODY = 16.0


@functools.cache
def ledge(height: float = LEDGE) -> RegionSource:
    """The yard with a ledge of `height` and no stairs: its links checked with the walk and with the jump."""
    from mapgen.sim.hullroutes import with_hull_links  # noqa: PLC0415
    from mapgen.sim.jumplinks import with_jump_links  # noqa: PLC0415

    low = yard(height)
    assert low.mesh is not None
    return RegionSource(with_jump_links(with_hull_links(low.sim, low.mesh), low.mesh), low.mesh)


def flooded(source: RegionSource, depth: float) -> RegionSource:
    """`source` with water `depth` deep over its floor."""
    side = 2.0 * SIDE * SPACING
    return RegionSource(with_water(source.sim, [((-side, -side, -20.0), (side, side, depth))]), source.mesh)


def nearest_area(source: RegionSource, point: Point) -> int:
    """The id of the area whose centre is nearest `point` (in x, y and z)."""
    centers = np.asarray([a.center for a in source.sim.areas], np.float64)
    return int(source.sim.areas[int(np.argmin(np.linalg.norm(centers - np.asarray(point), axis=1)))].id)


def center_of(source: RegionSource, point: Point) -> Point:
    """The centre of the area nearest `point`: the place both worlds are asked to walk to."""
    area = source.sim.areas[nearest_area(source, point)]
    return (float(area.center[0]), float(area.center[1]), float(area.center[2]))


# The hull field of each yard, with the yard so that its id is not used again. Worlds over one field object can share
# their compiled ticks.
_fields: dict[int, tuple[RegionSource, HullField]] = {}


def field_of(source: RegionSource) -> HullField:
    if id(source) not in _fields:
        corners = np.asarray([c for a in source.sim.areas for c in a.corners], np.float64)
        box = np.concatenate([corners[:, :2].min(axis=0) - PAD, corners[:, :2].max(axis=0) + PAD])
        span = (float(corners[:, 2].min()) - 4 * PAD, float(corners[:, 2].max()) + 4 * PAD)
        assert source.mesh is not None
        # As `level0tables` builds the field of a region and of a map.
        triangles = mesh_triangles(source.mesh, materials=source.mesh.face_materials)
        built = _field_with_doors(source.sim, source.mesh, triangles, box=box, span=span, view=True)
        _fields[id(source)] = (source, built)
    return _fields[id(source)][1]


def run_level0(
    source: RegionSource,
    start: Point,
    goal: Point,
    steps: int,
    *,
    gait: Gait | None = None,
    jumping: bool = False,
) -> Trace:
    """The learner of level 0's environment walking from `start` to `goal`, with a target parked out of the way. With
    `jumping` it presses the jump key when its body is less than a step's run from the ledge of the yard."""
    config = replace(
        # The same for every walk, so that they share one program: long enough for the longest, and with ladders.
        level0env.Level0Config(
            batch=2, episode_seconds=12.0, falling=True, ladder_training=True, crouch=True, jumping=jumping
        ),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    if gait is not None and gait.sights:
        # Only an order raises the sights, and only those of a gun: the one that level 1's learner carries.
        config = replace(config, orders=True, sights=True, guns="aim", weapon=attacker_weapons(1)[0])
    slides = gait is not None and gait.slide
    if slides:
        config = replace(config, stage=replace(config.stage, features=replace(config.stage.features, slide=True)))
    if gait is not None and gait.reload:
        config = replace(config, guns="full", gun=RELOADED)
    state, obs = level0env.reset(jax.random.key(3), config)
    if gait is not None:
        state = state._replace(slowed=jnp.full((2, 2), gait.slowed, jnp.float32))
        if gait.reload:
            state.gun["clip"] = jnp.ones_like(state.gun["clip"])
            state.gun["estimate"] = jnp.ones_like(state.gun["estimate"])
    position = state.motors.position.at[:, 0].set(jnp.asarray(start, jnp.float32))
    # A bot mounts a ladder only when its route takes it to the area across it, so the learner's route runs from the
    # area of the start to the area of the goal, as the order of level 1's learner does.
    route = np.tile(np.asarray(center_of(source, goal), np.float32), (state.route.shape[1], 1))
    route[0] = center_of(source, start)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]).astype(np.float32)
    # The learner looks along its walk and does not turn to its target during it: its view is random at reset, and a
    # walk across the view is slower.
    heading = np.asarray(goal, np.float64)[:2] - np.asarray(start, np.float64)[:2]
    yaw = jnp.full(state.motors.yaw.shape, np.degrees(np.arctan2(heading[1], heading[0])), jnp.float32)
    state = state._replace(
        motors=state.motors._replace(
            position=position, yaw=yaw, reaction_time=jnp.full(yaw.shape, steps * TICK + 1.0, jnp.float32)
        ),
        route=jnp.tile(jnp.asarray(route), (2, 1, 1)),
        route_arc=jnp.tile(jnp.asarray(arc), (2, 1)),
    )
    if slides:
        # The sprint before the slide went the way of the walk.
        way = jnp.asarray(heading / np.linalg.norm(heading), jnp.float32)
        state = state._replace(
            motors=state.motors._replace(
                sprint_time=jnp.full_like(state.motors.sprint_time, SPRINTED),
                heading=jnp.broadcast_to(way, state.motors.heading.shape),
            )
        )
    if gait is not None:
        # No random delay of the intents: a step more or less in a stance would be a difference between the levels.
        state = state._replace(
            history=state.history._replace(prone=jnp.zeros_like(state.history.crouch)),
            decision_noise=jnp.zeros_like(state.decision_noise),
        )
    stepper = jax.jit(level0env.step)
    positions, lost, yaws, punch = [], [], [], []
    for k in range(steps):
        # No aim target, as at the other levels: with one, the learner would own its view and walk back more slowly.
        action = level0env.walking_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.asarray(goal, jnp.float32), (2, 1)))
        if gait is not None:
            # At this level the order raises the sights, not the intent.
            fields = gait._replace(sights=False).fields(k * TICK)
            action = action._replace(**{name: jnp.broadcast_to(value, (2,)) for name, value in fields.items()})
            if gait.sights:
                state = level0env.with_order(state, _walk_order(state.order, goal, gait))
        if jumping:
            # The key goes up between two presses: a held key gives one jump.
            at = state.motors.position[:, 0]
            # Only from the floor below: on the ledge it would go on hopping.
            near = (at[:, 0] <= EDGE + HALF_BODY + RUN_SPEED * TICK) & (at[:, 2] < 1.0)
            action = action._replace(jump=near & (k % 2 == 0))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        positions.append(np.asarray(state.motors.position)[0, 0])
        lost.append(float(np.asarray(state.fall_lost)[0, 0]))
        yaws.append(float(np.asarray(state.motors.yaw)[0, 0]))
        punch.append(np.asarray(state.view_punch)[0])
    return Trace(np.asarray(positions), np.asarray(lost), np.asarray(yaws), np.asarray(punch))


def _walk_order(order: Any, goal: Point, gait: Gait) -> Any:
    """`order` (one for each of two episodes) made one to walk to `goal` by `gait` with the sights up, and no more."""
    no, none = jnp.zeros(2, jnp.bool_), jnp.full(2, -1, jnp.int32)
    return order._replace(
        **dict.fromkeys(("crouch", "prone", "slide", "fire", "reload", "has_aim_point", "has_pickup"), no),
        **dict.fromkeys(("move_to", "aim_at", "throw_kind"), none),
        primitive=jnp.zeros(2, jnp.int32),
        has_move_point=~no,
        move_point=jnp.tile(jnp.asarray(goal, jnp.float32), (2, 1)),
        speed=jnp.full(2, gait.speed, jnp.float32),
        sights=~no,
    )


def wait_whole_step(env: Any) -> None:
    """Let every bot of `env` wait the longest delay of an order. Else each bot draws whether it waits a step less, and
    a case compares two draws and not two levels."""
    for hook, own in zip(env.batch.hooks, env.batch.hook_state, strict=True):
        if isinstance(hook, Level0Hook):
            tree = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
            tree["early"] = np.zeros_like(np.asarray(tree["early"]))
            own.update(dict(zip(hook._names, jax.tree.leaves(tree), strict=True)))


def level1_env(
    source: RegionSource,
    start: Point,
    level0: Any = scripted_level0,
    *,
    switches: Level0Switches | None = None,
    carry: Any = (),
    rounds: int = 1,
    learners: int = 1,
    field: HullField | None = None,
    combat: bool = True,
    secondary_gun: bool = False,
    drops: bool = False,
    ahead: bool = False,
    sights: bool = False,
    jumping: bool = False,
    hull: bool = True,
    drawn_delay: bool = False,
    drawn_kits: bool = False,
    **more: Any,
) -> Level1Env:
    """A level-1 world of `learners` and one opponent on `source`, the learners moved to `start`. The opponent stands
    in the far corner, or with `ahead` where a learner that never turns looks, unless `opponents` says otherwise.
    `carry` is what one bot's `level0` starts with, `field` the hull field of `source`, built here unless given, and
    `more` are other fields of `Level1Config`. Without `combat` no level 0 plays the learner. With `drops` the items of
    the level contract are in the world. With `secondary_gun` every bot carries two guns, and an order can ask for the
    switch. With `jumping` the bots can jump. Without `hull` the world has no collision mesh. With `drawn_delay` each
    bot draws the delay of its orders, else all wait the same (`wait_whole_step`)."""
    nav = source.sim
    ids = tuple(a.id for a in nav.areas)
    region = Region(
        "parity", ids[0], ids, np.zeros((len(ids), 3), np.float32), ((),) * len(ids), np.eye(len(ids), dtype=np.bool_)
    )
    sim_map = region_sim_map(nav, region)
    tables = explosives.build_tables(sim_map, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    config = Level1Config(
        # The first stage has no teammates.
        stage=LEVEL1[min(learners, 2) - 1].stage,
        learners=learners,
        opponents_count=1,
        rounds=rounds,
        episode_seconds=60.0,
        combat=combat,
        contract=drops,
        area_rows=6 if drops else 0,
        secondary_gun=secondary_gun,
        drawn_kits=drawn_kits,
        heads=secondary_gun,
        sights=sights,
        jumping=jumping,
        **more,
    )
    if drops:
        config = replace(config, stage=replace(config.stage, features=replace(config.stage.features, drops=True)))
    env = Level1Env(
        sim_map,
        config,
        3,
        episode=on_the_games_server(sample_level1(config, 3, learners + 1)),
        explosive_tables=tables,
        level0=Level0Plug(level0, carry=carry, switches=Level0Switches() if switches is None else switches)
        if combat
        else None,
        hull_field=None if not hull else field_of(source) if field is None else field,
    )
    far = np.asarray(env.batch.state["positions"]).copy()
    far[:, :learners] = np.asarray(start, np.float32)
    far[:, learners] = np.asarray((SIDE * SPACING, start[1] if ahead else SIDE * SPACING, 0.0), np.float32)
    env.batch.state["positions"] = far
    env.batch.state["shot_from"] = far.copy()
    if not drawn_delay:
        wait_whole_step(env)
    return env


def set_carry(env: Level1Env, carry: Any) -> None:
    """Give the level 0 of each learner of `env` its own carry (rounds x learners, one row each)."""
    hook: Any = env.batch.hooks[0]
    own = env.batch.hook_state[0]
    tree = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
    tree["carry"] = tree["carry"]._replace(net=carry)
    for name, leaf in zip(hook._names, jax.tree.leaves(tree), strict=True):
        own[name] = np.asarray(leaf)


def move_to_area(env: Level1Env, area: int) -> Action:
    """The action that sends every learner of `env` to `area`."""
    from mapgen.sim.jaxskills import MOVE_TO  # noqa: PLC0415

    base, rounds = no_action(env.learners), env.config.rounds
    return Action(
        jnp.full((rounds, env.learners), MOVE_TO, jnp.int32),
        jnp.full((rounds, env.learners), area, jnp.int32),
        jnp.broadcast_to(base.point, (rounds, *base.point.shape)),
        jnp.broadcast_to(base.waypoints, (rounds, *base.waypoints.shape)),
    )


def run_level1(source: RegionSource, start: Point, goal: Point, steps: int, *, jumping: bool = False) -> Trace:
    """The learner of level 1's world walking from `start` to the area of `goal` under a `MOVE_TO` goal."""
    env = level1_env(source, start, jumping=jumping)
    goto = move_to_area(env, nearest_area(source, goal))
    positions, lost, yaws, punch = [], [], [], []
    for _ in range(steps):
        env.step(goto)
        positions.append(np.asarray(env.batch.positions)[0, 0].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, 0]))
        yaws.append(float(np.asarray(env.batch.state["view"])[0, 0, 0]))
        hook = next(h for h in env.batch.hooks if isinstance(h, Level0Hook))
        own = env.batch.hook_state[env.batch.hooks.index(hook)]
        state = jax.tree.unflatten(hook._tree, [own[name] for name in hook._names])
        punch.append(np.asarray(state["view_punch"])[0, 0])
    return Trace(np.asarray(positions), np.asarray(lost), np.asarray(yaws), np.asarray(punch))


def run_level1_opponent(source: RegionSource, start: Point, goal: Point, steps: int) -> Trace:
    """The opponent of level 1's world, a scripted bot, walking from `start` to the centre of the area of `goal` under
    a `MOVE_TO` goal, the learner standing in the far corner."""
    env = level1_env(source, start, opponents="goals")
    batch = env.batch
    places = np.asarray(batch.state["positions"]).copy()
    places[:, 0], places[:, 1] = places[:, 1].copy(), np.asarray(start, np.float32)
    batch.state["positions"] = places
    batch.state["shot_from"] = places.copy()
    batch.state["area_index"] = np.asarray(batch.area_at(jnp.asarray(places)))
    stay = move_to_area(env, nearest_area(source, (SIDE * SPACING, SIDE * SPACING, 0.0)))
    go = move_to_area(env, nearest_area(source, goal))
    positions, lost, yaws = [], [], []
    for _ in range(steps):
        env.step(stay, go)
        positions.append(np.asarray(batch.positions)[0, 1].copy())
        lost.append(100.0 - float(np.asarray(batch.state["health"])[0, 1]))
        yaws.append(float(np.asarray(batch.state["view"])[0, 1, 0]))
    return Trace(np.asarray(positions), np.asarray(lost), np.asarray(yaws))


GUN_NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def run_level1_gait(source: RegionSource, start: Point, goal: Point, steps: int, gait: Gait) -> Trace:
    """`run_level1` for a learner whose level 0 walks by `gait`. The step before the walk, in
    which the bot has no order yet, is left out."""
    env = level1_env(source, start, follows, carry=habits(gait=gait), sights=gait.sights)
    if gait.sights:
        # The rack of a fresh gun keeps its sights down, and level 0's walk starts after it.
        _ready_guns(env)
    if gait.reload:
        held = _give_gun(env, RELOADED)
        for name in ("gun_clip", "gun_estimate"):
            held[name] = jnp.ones_like(held[name])
    hook: Any = env.batch.hooks[0]
    hook.slides = gait.slide
    goto = move_to_area(env, nearest_area(source, goal))
    positions, lost = [], []
    for step in range(steps + 1):
        if step == 1:
            env.batch.state["slowed"] = np.full_like(env.batch.state["slowed"], gait.slowed)
        if gait.slide and step == 1:
            tree = _hook_tree(env, hook, 0)
            tree["motor"] = tree["motor"]._replace(sprint_time=np.full_like(tree["motor"].sprint_time, SPRINTED))
            for name, leaf in zip(hook._names, jax.tree.leaves(tree), strict=True):
                env.batch.hook_state[0][name] = leaf
        env.step(goto)
        positions.append(np.asarray(env.batch.positions)[0, 0].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, 0]))
    return Trace(np.asarray(positions[1:]), np.asarray(lost[1:]))


def level2_env(
    source: RegionSource,
    start: Point,
    goal: Point,
    side: str = "attack",
    *,
    stage: Any = None,
    size: int = 1,
    rounds: int = 1,
    tables: Any = None,
    walks: bool = True,
    zone: Sequence[int] = (),
    server: GameSettings | None = None,
    field: HullField | None = None,
    drawn_delay: bool = False,
    beside: Sequence[float] = (0.0,),
    skill: float | None = None,
    objective: str = "capture_zone",
    **config: Any,
) -> Any:
    """Level 2's world with one bot of `side` spawned in the area of `start`, ordered aggressively to the area of `goal`
    by its commander. The enemy stands in the far corner.

    `stage` (else the one-checkpoint stage), `size` (bots on each side), `rounds`, the explosive `tables`, the `server`
    settings and `config` (other fields of `Level2Config`) make other worlds, and `objective` is the kind of the
    objective. Without `walks` nobody has an order.
    `zone`: more areas of the objective. A bot can be ordered only to an area that the stage's plans name, and these
    are named. `field` is the hull field, built from `source` unless given. `drawn_delay` is as in
    `level1_env`. Each side has a spawn point in its area for each of `beside`, so far from the middle along y: an area
    of the yard is too narrow for a second one. Every bot has the `skill`, or, without one, the default knobs of level 0
    under its motor."""
    from mapgen.sim import level2env  # noqa: PLC0415
    from mapgen.sim.level2env import (  # noqa: PLC0415
        UTILITY_NONE,
        CommanderKnobs,
        Level2Config,
        Level2Env,
        Orders,
        sample_episode,
    )
    from mapgen.sim.map import SimObjective, SimStage, SimZone  # noqa: PLC0415
    from mapgen.sim.ordercontract import GOAL_TAKE  # noqa: PLC0415
    from tests.sim.test_level2env import ONE  # noqa: PLC0415

    nav = source.sim
    origin, target, other = nearest_area(source, start), nearest_area(source, goal), nav.areas[-1].id
    attack, defend = (origin, other) if side == "attack" else (other, origin)

    def centre(area: int) -> Point:
        return tuple(float(x) for x in nav.areas[area].center)  # ty: ignore[invalid-explicit-return]

    def spawns(area: int) -> tuple[Point, ...]:
        x, y, z = centre(area)
        return tuple((x, y + off, z) for off in beside)

    zones = SimStage(
        0,
        SimObjective(objective, centre(target), tuple({target, *(int(area) for area in zone)})),
        SimZone("attack", 2, spawns(attack), (attack,)),
        SimZone("defend", 3, spawns(defend), (defend,)),
    )
    settings = Level2Config(stage=stage or ONE, attackers=size, defenders=size, rounds=rounds, learner=side, **config)  # ty: ignore[invalid-argument-type]
    # The commander hears every report at once: no order is late or refused by chance.
    # The world plays the same server as level 0.
    drawn = on_the_games_server(replace(sample_episode(settings, 3), knobs=CommanderKnobs()))
    if skill is None:
        fixed = mock.patch.multiple(
            level2env, knobs_at=lambda _skill: DEFAULT_KNOBS, reaction_of=lambda skill: knobs_at(skill).reaction_time
        )
    else:
        drawn, fixed = replace(drawn, skill=(skill,) * len(drawn.skill)), contextlib.nullcontext()
    with fixed:
        env = Level2Env(
            replace(nav, attacking_team=2, stages=(zones,)),
            settings,
            3,
            episode=drawn if server is None else replace(drawn, settings=server),
            hull_field=field_of(source) if field is None else field,
            explosive_tables=tables,
        )
    if not drawn_delay:
        wait_whole_step(env)

    if not walks:
        return env

    def one(value: float, dtype: Any) -> Any:
        return jnp.full((rounds, size), value, dtype)

    env.set_orders(
        Orders(
            one(0, jnp.int32),
            one(target, jnp.int32),
            one(-1, jnp.int32),
            one(0.0, jnp.float32),
            one(-1, jnp.int32),
            one(UTILITY_NONE, jnp.int32),
            one(-1, jnp.int32),
            one(GOAL_TAKE, jnp.int32),
            one(1.0, jnp.float32),
            one(-1, jnp.int32),
            one(-1, jnp.int32),
        ),
        side=side,  # ty: ignore[invalid-argument-type]
    )
    return env


class CarriesOutOrders:
    """A stand-in for a level-1 network: each bot carries out the order that its observation gives it."""

    def __init__(self, config: Level1Config, sim_map: SimMap) -> None:
        from mapgen.sim.level1policy import ScriptedLevel1Policy  # noqa: PLC0415

        # Without charges in its script: what it does with one is decided here.
        env: Any = SimpleNamespace(config=config, sim_map=sim_map, explosives=ExplosiveFeatures(), seed=0)
        self._policy = ScriptedLevel1Policy(env)
        self._charged: Any = False  # R x L: the bots that had an order for a charge

    def __call__(self, obs: Any) -> Action:
        utility, age = np.asarray(obs.utility_kind), np.asarray(obs.utility_age)
        self._policy._rounds = len(age)
        if self._policy._parts is not None:
            # An order for a throw that came just now is a new one, also when it repeats the last.
            decide, inputs, state = self._policy._parts
            state = {**state, "thrown": state["thrown"] & (age >= DECISION_STEP / 2)}
            self._policy._parts = decide, inputs, state
        action = self._policy(obs)
        orders = action.orders
        assert orders is not None
        # An order for a charge is an order to use it: from then on the bot asks for the blast at every decision.
        self._charged = self._charged | utility[..., UTILITY_KINDS.index("c4")].astype(bool)
        asks = jnp.asarray(self._charged)
        orders = orders._replace(active=orders.active | asks, detonate=asks)
        if obs.own_plant is not None:
            from mapgen.sim.level1policy import _DecideScript  # noqa: PLC0415

            # In the area of the order it plants the charge, where a surface is near, as the scripted skills do.
            area = np.asarray(_DecideScript._area_at(self._policy._inputs, obs.position + obs.utility_center))
            here = utility[..., UTILITY_KINDS.index("c4")].astype(bool) & (area == np.asarray(obs.area))
            orders = orders._replace(plant=jnp.asarray(here))
        # Without a goal it stays where it is, as under the scripted skills.
        goal = np.asarray(obs.order_kind).any(axis=-1)
        # It has no say about pickups, lights and lasers: the order that a situation gives stands.
        orders = orders._replace(pickup_slot=None, has_pickup=None, pickup_point=None, siderail=None, night_vision=None)
        orders = orders._replace(suicide=None)
        return action._replace(kind=jnp.where(goal, action.kind, NO_GOAL), orders=orders)


@contextlib.contextmanager
def learned_level_1(live_grenades: bool = False) -> Generator[None]:
    """Inside it `level2_env` builds worlds over a learned level 1, which carries out its orders and, with
    `live_grenades`, remembers the grenades and charges that it sees."""
    from mapgen.sim import level2lower  # noqa: PLC0415

    config = Level1Config(
        stage=LEVEL1[0].stage,
        area_rows=6,
        heads=True,
        contract=True,
        live_grenades=live_grenades,
        # Its decisions are scripted, so its triggers wait as those of the scripted level 1 do: in the scenes of the
        # charges the thrower stands in the blast and asks for the trigger at every step.
        charge_hold=True,
    )
    built = level2lower.level1_env
    policies: dict[int, CarriesOutOrders] = {}  # by the lower levels of a world, which live as long as it does

    def build(lower: Any, outer: Any, **rest: Any) -> Any:
        policies[id(lower)] = CarriesOutOrders(config, outer.sim_map)
        return built(lower, outer, **rest)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level2lower.PlayedLower, "act", lambda lower, obs: policies[id(lower)](obs))
        patch.setattr(level2lower, "played", lambda _lower: level2lower.PlayedLower(config))
        patch.setattr(level2lower, "level1_env", build)
        yield


def run_level2(
    source: RegionSource,
    start: Point,
    goal: Point,
    steps: int,
    side: str = "attack",
    *,
    jumping: bool = False,
    slowed: float = 1.0,
) -> Trace:
    """The bot of `side` in level 2's world walking from the area of `start` to the area of `goal`. With
    `slowed` a bullet hit leaves it that speed factor, and its walk starts with the hit: an order can take a step to
    arrive, and a step in which the bot still stands is left out."""
    env = level2_env(source, start, goal, side, jumping=jumping)
    bot = 0 if side == "attack" else 1
    positions, lost, yaws, waited = [], [], [], False
    stands = slowed != 1.0
    while len(positions) < steps:
        place = np.asarray(env.batch.positions)[0, bot].copy()
        if stands:
            env.batch.state["slowed"] = np.full_like(env.batch.state["slowed"], slowed)
        env.tick()
        waits = stands and np.array_equal(place, np.asarray(env.batch.positions)[0, bot])
        assert not (waits and waited), "the order of the bot never arrives"
        stands, waited = waits, waits
        if waits:
            continue
        positions.append(np.asarray(env.batch.positions)[0, bot].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, bot]))
        yaws.append(float(np.asarray(env.batch.state["view"])[0, bot, 0]))
    return Trace(np.asarray(positions), np.asarray(lost), np.asarray(yaws))


def run_level2_across(source: RegionSource, start: Point, goal: Point, steps: int) -> Trace:
    """`run_level2` for a bot that keeps an enemy in view at a right angle to its walk along y: a level-2 bot looks at
    the enemy it sees. Each step puts the enemy back beside the bot, and no fire kills either: a burst takes more than
    a full health in one step. The enemy fires back and a hit slows a bot, so each step also takes that slowing off."""
    env = level2_env(source, start, goal)
    positions, lost = [], []
    for _ in range(steps):
        for name in ("positions", "shot_from"):
            places = np.asarray(env.batch.state[name]).copy()
            places[0, 1] = places[0, 0] + np.asarray((SPACING * 2, 0.0, 0.0), np.float32)
            env.batch.state[name] = places
        env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), UNKILLABLE)
        env.batch.state["slowed"] = np.ones_like(np.asarray(env.batch.state["slowed"]))
        env.tick()
        assert np.asarray(env.batch.state["alive"]).all()
        assert np.asarray(env.batch.sight)[0, 0, 1], "the bot does not see the enemy beside it"
        positions.append(np.asarray(env.batch.positions)[0, 0].copy())
        lost.append(0.0)
    return Trace(np.asarray(positions), np.asarray(lost))


# The gun of the shot cases: the one that level 1's learner and level 2's attacker hold (`held_weapon`).
SHOT_WEAPON = "weapon_mp5"
SHOT_DISTANCE = 400.0
SHOT_YAW_DEGREES = 0.6
FLOOR_START: Point = (192.0, 0.0, 0.0)


def shot_level0(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The health a learner's round takes from a standing target in `armour` in level 0: the round lands
    `yaw_degrees` to the side of the chest, at `distance` units."""
    from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

    model = hit_model(SHOT_WEAPON, armour=armour)
    return float(landing_damage(model, yaw_degrees, 0.0, distance)[1])


def side_shot_level0(yaw_degrees: float, armour: str) -> float:
    """The health a learner's round takes from a standing target in `armour`, turned a quarter turn, in level 0:
    `yaw_degrees` off the aim point. The shooter looks along +x and the target along +y."""
    from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

    model = hit_model(SHOT_WEAPON, armour=armour)._replace(facing=jnp.float32(90.0))
    return float(landing_damage(model, yaw_degrees, 0.0, SHOT_DISTANCE, 0.0)[1])


def side_shot_level1(yaw_degrees: float, armour: str) -> float:
    """The same round in level 1's world: the target's motor publishes its facing."""
    return _shot_in("level 1", _shot_env1(), armour, yaw_degrees, SHOT_DISTANCE, target_yaw=90.0)


def side_shot_level2(yaw_degrees: float, armour: str) -> float:
    """The same round in level 2's world."""
    return _shot_in("level 2", _shot_env2(), armour, yaw_degrees, SHOT_DISTANCE, target_yaw=90.0)


# A wall between a shooter and a target on the floor of the yard, both at eye height.
WALL_SHOT_WEAPON = "weapon_m4a1"
WALL_SHOT: tuple[Point, Point] = ((192.0, 0.0, 64.0), (320.0, 0.0, 64.0))
WALL_SHOT_AT = 251.0


@functools.cache
def walled_yard(thick: float, *, glass: bool = False, breaks: bool = False) -> RegionSource:
    """The yard with a wall `thick` units thick between the ends of `WALL_SHOT`, of the material of every brush. With
    `glass` it is glass that no round breaks, and with `breaks` too a window that the first one does. A thickness of 0
    gives an upright sheet of terrain."""
    from mapgen.geometry.materials import NAMES  # noqa: PLC0415
    from mapgen.sim.wall_penetration import BRUSH_MATERIAL  # noqa: PLC0415

    open_yard = yard(sees=True)
    ground, wall = open_yard.mesh, _box_mesh([(WALL_SHOT_AT, -60.0, 0.0, WALL_SHOT_AT + (thick or 4.0), 60.0, 130.0)])
    assert ground is not None
    sides = wall.faces if thick else wall.faces[(wall.vertices[wall.faces][:, :, 0] == WALL_SHOT_AT).all(axis=1)]
    faces = np.concatenate([ground.faces, sides + len(ground.vertices)])
    code = next(code for code, name in NAMES.items() if name == BRUSH_MATERIAL)
    mesh = CollisionMesh(
        np.concatenate([ground.vertices, wall.vertices]),
        faces,
        face_materials=np.full(len(faces), code, np.uint8),
        sheet_faces=(np.arange(len(faces)) >= len(ground.faces)) & (thick == 0.0),
        glass_faces=(np.arange(len(faces)) >= len(ground.faces)) & glass,
        pane_faces=(np.arange(len(faces)) >= len(ground.faces)) & breaks,
    )
    if not breaks:
        return RegionSource(open_yard.sim, mesh)
    low, high = (WALL_SHOT_AT, -60.0, 0.0), (WALL_SHOT_AT + thick, 60.0, 130.0)
    source = RegionSource(replace(open_yard.sim, doors=(replace(WINDOW, mins=low, maxs=high),)), mesh)
    _fields[id(source)] = (source, _field_with_breakables(source))
    return source


def wall_factor_level0(source: RegionSource) -> float:
    """The share of its damage that a round keeps from one end of `WALL_SHOT` to the other, by level 0's own walls."""
    config = level0env.Level0Config(
        batch=2,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        weapon=WALL_SHOT_WEAPON,
        target_health=True,
        region_count=1,
        held_out=(),
        region_sources={"parity_coop": source},
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    assert np.asarray(state.has_hull)[0]
    own = ["round_origin", "round_clear", "map_id", "sight_origin", "has_target", "has_hull"]
    own += [] if state.breaking is None else ["breaking_taken"]
    one = state._replace(**{name: getattr(state, name)[0] for name in own})._replace(has_target=jnp.bool_(True))
    shooter = jax.tree.map(lambda leaf: leaf[0, 0], state.motors)
    start, end = (jnp.asarray(p, jnp.float32) for p in WALL_SHOT)
    shooter = shooter._replace(position=start.at[2].set(0.0))
    return float(level0env._through(one, state.hit_model)["through"](shooter, end, jnp.bool_(True)))


def wall_factor_level1(source: RegionSource) -> float:
    """The same share in level 1's world, by its batch's own walls."""
    return _wall_factor_in(level1_env(source, FLOOR_START))


def wall_factor_level2(source: RegionSource) -> float:
    """The same share in level 2's world."""
    return _wall_factor_in(level2_env(source, FLOOR_START, FLOOR_START))


def _wall_factor_in(env: Any) -> float:
    from mapgen.sim import bullet_pierce  # noqa: PLC0415

    core = {name: jnp.asarray(leaf[0]) for name, leaf in env.batch.state.items()}
    ends = jnp.asarray(WALL_SHOT, jnp.float32)
    core |= {
        "positions": ends.at[:, 2].set(0.0),
        "eye_offset": ends * jnp.array([0.0, 0.0, 1.0]),
        "alive": jnp.ones(2, jnp.bool_),
        "motor_driven": jnp.ones(2, jnp.bool_),
    }
    off = jnp.array([[jnp.inf, 0.0], [jnp.inf, jnp.inf]])
    used = env.batch.shot_walls(core, env.batch.shot_lines(core), off)[0, 1]
    curves = tuple(rows[0] for rows in level0env._pierce_rows([WALL_SHOT_WEAPON]))
    return float(bullet_pierce.factor_after(used, ends[1, 0] - ends[0, 0], curves))


def held_weapon(env: Any) -> str:
    """The gun whose damage agent 0 of `env` deals: the row of its engagement's bullets."""
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    engagement: Any = next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))
    return str(engagement._bullets.weapons[0])


def level1_engagement(env: Level1Env) -> Any:
    """The `JaxEngagement` hook of a level-1 world."""
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    return next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))


def shot_level1(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The same round in level 1's world, by the world's own `JaxEngagement._bullet_hits`."""
    return _shot_in("level 1", _shot_env1(), armour, yaw_degrees, distance)


def shot_level2(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The same round in level 2's world (the attacker shoots the defender), by its own engagement."""
    return _shot_in("level 2", _shot_env2(), armour, yaw_degrees, distance)


@functools.cache
def _shot_env1() -> Level1Env:
    return level1_env(yard(), FLOOR_START)


@functools.cache
def _shot_env2() -> Any:
    return level2_env(yard(), FLOOR_START, FLOOR_START)


def slowed_by_a_shot(level: str, armour: str = "heavy") -> float:
    """The factor that a round in the chest of a target in `armour` leaves on its top speed."""
    if level == "level0":
        from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

        group = landing_damage(hit_model(SHOT_WEAPON, armour=armour), SHOT_YAW_DEGREES, 0.0, SHOT_DISTANCE)[0]
        return float(after_hit(1.0, group))
    env = _shot_env1() if level == "level1" else _shot_env2()
    return float(_after_shot(level, env, armour, SHOT_YAW_DEGREES, SHOT_DISTANCE)["slowed"][1])


def _shot_in(
    level: str, env: Any, armour: str, yaw_degrees: float, distance: float, *, target_yaw: float | None = None
) -> float:
    """The health that the round of `_after_shot` takes from agent 1."""
    return 100.0 - float(_after_shot(level, env, armour, yaw_degrees, distance, target_yaw=target_yaw)["health"][1])


def _after_shot(
    level: str, env: Any, armour: str, yaw_degrees: float, distance: float, *, target_yaw: float | None = None
) -> Any:
    """The core state after agent 0's round at agent 1 in `env`'s engagement: the shooter's view is `yaw_degrees` off
    the line to the target, as a motor-driven shooter's view carries its aim, and the target's armour factor is the one
    its engagement gives it. The bot must hold the gun of level 0's round.
    With `target_yaw` the target's body faces that way (degrees); without it the round reads the front map on its own
    axes, as `shot_level0` does. Only the inputs of the hit are fixed: who fires, the distance and the (zero) weapon
    spread."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mapgen.sim import bullet_damage  # noqa: PLC0415
    from mapgen.sim.armour import group_factor  # noqa: PLC0415
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    held = held_weapon(env)
    assert held == SHOT_WEAPON, f"the bot of {level} fires a {held}, level 0's fires a {SHOT_WEAPON}"
    engagement: Any = next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))
    core = {name: leaf[0] for name, leaf in env.batch.state.items()}
    positions = np.asarray(core["positions"]).copy()
    positions[0] = FLOOR_START
    positions[1] = (FLOOR_START[0] + distance, FLOOR_START[1], FLOOR_START[2])
    core["positions"] = jnp.asarray(positions)
    core["shot_from"] = jnp.asarray(positions)
    core["view"] = jnp.asarray([[yaw_degrees, 0.0], [np.nan, np.nan]], jnp.float32)
    core["health"] = jnp.full(2, 100.0, jnp.float32)
    core["alive"] = jnp.ones(2, jnp.bool_)
    core["round_over"] = jnp.zeros((), jnp.bool_)
    own = {
        "aim_group": jnp.full(2, bullet_damage.HIT_GROUPS.index("chest"), jnp.int32),
        "armour_groups": jnp.asarray(
            [[1.0] * len(bullet_damage.HIT_GROUPS), [group_factor(armour, g) for g in bullet_damage.HIT_GROUPS]],
            jnp.float32,
        ),
    }
    facing = None
    if target_yaw is not None:
        core["body_yaw"] = jnp.asarray([0.0, target_yaw], jnp.float32)
        turned = {"facing": jnp.zeros(2, jnp.float32), "facing_from": core["positions"]}
        facing = engagement._facing(core, {**own, **turned}, jnp.zeros((2, 2), jnp.bool_))
    after, *_ = engagement._bullet_hits(
        core,
        own,
        facing=facing,
        key=jax.random.key(0),
        guns={"shots": jnp.asarray([1, 0], jnp.int32), "shot_at": jnp.zeros(2), "kit": jnp.arange(2)},
        tables=SimpleNamespace(
            melee=None,
            spread_tan=jnp.zeros(2, jnp.float32),
            spread_pitch=1.0,
            pellets=jnp.ones(2, jnp.int32),
            cycle=jnp.full(2, 0.1),
        ),
        has=jnp.asarray([True, False]),
        target=jnp.asarray([1, 0], jnp.int32),
        distance=jnp.full(2, distance, jnp.float32),
        walls=jnp.where(jnp.eye(2, dtype=jnp.bool_), jnp.inf, 0.0),
    )
    return after


GUN_NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def _held_guns(env: Level1Env) -> dict[str, Any]:
    return next(s for s in env.batch.hook_state if "gun_clip" in s)


def with_silence(tables: Any, like: Any) -> Any:
    """`tables` with columns of silence where they have no sounds and the guns `like` do: a gun made for a test has no
    sounds, and the program of a world reads the columns of them."""
    guns = tables.magazine.shape[0]
    return tables._replace(
        **{
            name: jnp.zeros((guns, *column.shape[1:]), column.dtype)
            for name in ("noise", "dry_noise", "hit_noise")
            if (column := getattr(like, name)) is not None and getattr(tables, name) is None
        }
    )


def _hold(env: Level1Env, gun: Gun) -> Any:
    """Make `gun` the gun of both bots of a level-1 world, and give its tables. They have a place for as many spare
    magazines as those of the world's own guns, so worlds with other guns share one program."""
    engagement, tables = level1_engagement(env), gun_tables([gun, gun])
    spare = engagement._guns.start_mags.shape[1] - tables.start_mags.shape[1]
    assert spare >= 0, "the gun has more spare magazines than the world has places"
    engagement._guns = with_silence(
        tables._replace(start_mags=jnp.pad(tables.start_mags, ((0, 0), (0, spare)))), engagement._guns
    )
    return engagement._guns


def _give_gun(env: Level1Env, gun: Gun) -> dict[str, Any]:
    """Puts `gun` in the hands of both bots of a level-1 world, and gives the engagement's state of their guns."""
    tables = _hold(env, gun)
    held = _held_guns(env)
    for name, value in gun_state([gun, gun], tables, 1).items():
        if "gun_" + name in held or name in ("queue", "held"):
            held["gun_" + name] = jnp.asarray(value)
    return held


CLIMB_TICKS = 12
# Health that no burst takes away, small enough that a 32-bit float still holds the loss of one round.
UNKILLABLE = 1e5


def _even(table: Any) -> Any:
    """The recoil `table` with the same kick for every round and no spread, so that worlds with other random draws
    compare."""
    return table._replace(
        vertical=jnp.full_like(table.vertical, 2.7),
        lateral=jnp.full_like(table.lateral, 0.5),
        aim_punch=jnp.full_like(table.aim_punch, 0.5),
        spread=jnp.zeros_like(table.spread),
    )


def _start_level0(ticks: int, weapon: str) -> tuple[Any, Any]:
    config = level0env.Level0Config(
        batch=1,
        episode_seconds=ticks * TICK + 2.0,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        weapon=weapon,
        map_seeds=1,
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    return state._replace(recoil_table=_even(state.recoil_table)), obs


class HeldAlone(NamedTuple):
    """What came of a learner of level 0 that held the trigger and asked for no turn."""

    climbed: float  # degrees that its view went up
    fired: int


def _standing(action: Any) -> Any:
    """`action` without its move: the scripted bot of level 0 walks to its goal, and a walk scales the kick."""
    return action._replace(
        has_move_point=jnp.zeros_like(action.has_move_point), move_to=jnp.full_like(action.move_to, -1)
    )


def hold_level0(ticks: int, weapon: str | None = None) -> HeldAlone:
    """Level 0's learner after `ticks` steps of holding the trigger, with an even kick (`_even`)."""
    state, obs = _start_level0(ticks, weapon or attacker_weapons(1)[0])
    stepper = jax.jit(level0env.step)
    start, clip = np.asarray(state.motors.pitch)[0, 0], np.asarray(state.gun["clip"])[0, 0]
    for k in range(ticks):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = _standing(action)._replace(fire=jnp.ones_like(action.fire), view_change=jnp.zeros((1, 2), jnp.float32))
        result = stepper(state, action)
        state, obs = result.state, result.observation
    return HeldAlone(
        climbed=float(np.asarray(state.motors.pitch)[0, 0] - start),
        fired=int(clip - np.asarray(state.gun["clip"])[0, 0]),
    )


def _ready_guns(env: Level1Env) -> None:
    """Every gun of `env` as after its first draw, so that the first round does not wait for the rack of the spawn."""
    held = _held_guns(env)
    held["gun_wait"] = np.zeros_like(np.asarray(held["gun_wait"]))
    held["gun_racked"] = np.ones_like(np.asarray(held["gun_racked"]))


def _hold_trigger(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    # Level 1's order asks for a reload where level 0's does not, and a gun that reloads fires nothing.
    turn = jnp.zeros(2, jnp.float32)
    return to_intents(order)._replace(fire=jnp.bool_(True), reload=jnp.bool_(False), view_change=turn), carry


def _even_recoil(env: Level1Env) -> Any:
    """The level 0 hook of `env`, its learner's recoil made even. The recoil table is an input of the compiled tick, as
    every device array of a hook is, so envs with other tables can share that tick."""
    hook = env._level0_hook
    assert hook is not None
    hook.recoil_tables = _even(hook.recoil_tables)
    return hook


# Guns whose rounds leave 6 and 13 server ticks apart.
CORRECTED_CYCLES = {6: 6 / 64, 13: 13 / 64}


def _slow_gun(ticks: int) -> Gun:
    """A gun with this many server ticks between rounds, and as many magazines as the one it takes the place of."""
    return Gun(cycle=CORRECTED_CYCLES[ticks], magazine=30, spares=4, chamber=False, tactical=1.0, empty=1.5)


def corrected_level0(ticks: int, steps: int = 20) -> np.ndarray[Any, Any]:
    """How far (degrees, up) each of a level 0 learner's rounds leaves off the level line, while the
    learner holds the trigger and turns the pitch it reads back to 0. The gun fires every `ticks` server ticks."""
    state, obs = _start_level0(steps, attacker_weapons(1)[0])
    cycle = CORRECTED_CYCLES[ticks]
    state = state._replace(
        recoil_table=state.recoil_table._replace(cycle=jnp.float32(cycle)), gun_table=gun_tables([_slow_gun(ticks)])
    )
    stepper = jax.jit(level0env.step)

    @jax.jit
    def leaves(state: Any, action: Any) -> Any:
        def one(s: Any, a: Any) -> Any:
            learner = level0env._motor_phase(s, a).learner
            return learner.pitch + learner.punch[1] + kick_before_shot(s.recoil_table, s.recoil)[1]

        return jax.vmap(one, in_axes=(level0env.EPISODE_AXES, 0))(state, action)[0]

    off = []
    for k in range(steps):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        turn = jnp.stack([jnp.zeros_like(obs.pitch), -obs.pitch], axis=-1)
        # No aim: a bot holds its view still while it reacts to a new target.
        no_aim = {"aim_at": jnp.full_like(action.aim_at, -1), "has_aim_point": jnp.zeros_like(action.has_aim_point)}
        action = _standing(action)._replace(fire=jnp.ones_like(action.fire), view_change=turn, **no_aim)
        pitch, clip = float(leaves(state, action)), int(state.gun["clip"][0, 0])
        result = stepper(state, action)
        state, obs = result.state, result.observation
        if int(state.gun["clip"][0, 0]) < clip:
            off.append(pitch)
    return np.asarray(off)


def corrected_level1(ticks: int, steps: int = 20) -> np.ndarray[Any, Any]:
    """`corrected_level0` in level 1's world."""
    source = yard(sees=True)
    # No reload: an order asks for one when no enemy is in sight, and level 0's own case never does. No aim either: the
    # rounds of a bot that reacts to a new target leave while it holds its view still.
    does = habits(trigger=HELD, levels=True, blind=True)
    env = level1_env(source, FLOOR_START, owns_view, carry=does, ahead=True)
    hook = _even_recoil(env)
    hook.recoil_tables = hook.recoil_tables._replace(
        cycle=jnp.full_like(hook.recoil_tables.cycle, CORRECTED_CYCLES[ticks])
    )
    gun = _slow_gun(ticks)
    tables = _hold(env, gun)
    held = _held_guns(env)
    # The guns start ready, as the learner's of level 0 does here.
    ready = {"wait": np.zeros((1, 2), np.float32), "racked": np.ones((1, 2), bool)}
    for name, value in (gun_state([gun, gun], tables, 1) | ready).items():
        if "gun_" + name in held:
            held["gun_" + name] = jnp.asarray(value)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    off = []
    for _ in range(steps):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        state = env.batch.state
        if int(np.asarray(state["shots_fired"])[0, 0]):
            off.append(float(np.asarray(state["view"])[0, 0, 1] + np.asarray(state["kick_ahead"])[0, 0, 1]))
    return np.asarray(off)


# The carry of `watch_view` before its first step: no view seen yet.
NO_VIEW_SEEN = np.float32(-90.0)


def watch_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that walks where its order says and never turns, with the highest pitch it has seen as its carry."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params
    return to_intents(order)._replace(view_change=jnp.zeros(2, jnp.float32)), jnp.maximum(carry, own.view[1])


def highest_view(env: Level1Env) -> float:
    """The highest pitch that the learner of `env`, a `watch_view`, has seen."""
    return float(_carry_of(env)[0, 0])


def _carry_of(env: Level1Env) -> Any:
    """What the level 0 of each learner of `env` carries now (rounds x learners)."""
    hook, own = env._level0_hook, env.batch.hook_state[0]
    assert hook is not None
    return jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])["carry"].net


def landing_view_level0(start: Point, goal: Point, ticks: int) -> float:
    """The most degrees that a walk of a level 0 learner off a ledge throws the view it sees below its aim."""
    config = replace(
        level0env.Level0Config(batch=2, episode_seconds=ticks * TICK + 2.0, falling=True),
        region_sources={"parity_coop": yard()},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    position = state.motors.position.at[:, 0].set(jnp.asarray(start, jnp.float32))
    state = state._replace(motors=state.motors._replace(position=position))
    stepper, most = jax.jit(level0env.step), 0.0
    for k in range(ticks):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.asarray(goal, jnp.float32), (2, 1)))
        result = stepper(state, action._replace(view_change=jnp.zeros((2, 2), jnp.float32)))
        state, obs = result.state, result.observation
        most = max(most, float(np.asarray(state.motors.pitch)[0, 0] - np.asarray(obs.pitch)[0]))
    return most


def landing_view_level1(start: Point, goal: Point, ticks: int) -> float:
    """The same for a learner of level 1's world: the lowest pitch its level 0 is given, its aim being level."""
    env = level1_env(yard(), start, owns_view, carry=habits())
    goto = move_to_area(env, nearest_area(yard(), goal))
    for _ in range(ticks):
        env.step(goto)
    assert float(np.asarray(env.batch.state["view"])[0, 0, 1]) == 0.0
    return float(_carry_of(env).lowest[0, 0])


def climb_level1(ticks: int = CLIMB_TICKS) -> float:
    """The degrees that the view of a learner in level 1's world climbs for each round it fires, over `ticks` steps of
    holding the trigger at an enemy it sees (made unkillable, so the trigger stays held) and asking for no turn."""
    source = yard(sees=True)
    env = level1_env(source, FLOOR_START, owns_view, carry=habits(trigger=HELD), ahead=True)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    start, fired = 0.0, 0
    for k in range(ticks + 1):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        if k == 0:
            # The view is not set before the first step.
            start = float(np.asarray(env.batch.state["view"])[0, 0, 1])
        if k < ticks:
            # The last step's rounds have not kicked the view yet.
            fired += int(np.asarray(env.batch.state["shots_fired"])[0, 0])
    return (float(np.asarray(env.batch.state["view"])[0, 0, 1]) - start) / max(fired, 1)


STANCE_TICKS = 30
KICK_EPISODES = 8
# A learner that stands with an empty stamina bar, as a "stance" of `kick_share`.
TIRED = "tired"


def _empty_bars(env: Any) -> None:
    """Take all stamina from the bots of level 1's world."""
    hook, state = env._level0_hook, env.batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    tree["motor"] = tree["motor"]._replace(stamina=jnp.zeros_like(tree["motor"].stamina))
    state.update(zip(hook._names, jax.tree_util.tree_leaves(tree), strict=True))


def _in_stance(stance: str) -> Habits:
    """The habits of a bot that holds the trigger and a stance (`sights`: standing with its sights up) and asks for no
    turn."""
    return habits(trigger=HELD, stance={"crouch": 1, "prone": 2}.get(stance, 0), sights=stance == "sights")


# A weapon and its upgrades.
Fitted = tuple[str, tuple[str, ...]]


def _form_index(fitted: Fitted) -> int:
    """The row of a weapon with its upgrades in the catalogue that level 0 draws its guns from."""
    forms = zip(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), strict=True)
    return list(forms).index(fitted)


@contextmanager
def every_kit_has(fitted: Fitted) -> Generator[None]:
    """Worlds with drawn kits that are built in this block deal kits whose only gun is `fitted`."""
    from unittest import mock  # noqa: PLC0415

    from mapgen.sim import kit_table  # noqa: PLC0415
    from mapgen.sim.kit_draw import DrawnGun  # noqa: PLC0415

    real, guns = kit_table.table, (DrawnGun(*fitted),)

    def table(pool: Any, kits: Any, *rest: Any) -> Any:
        return real(pool, [replace(kit, guns=guns) for kit in kits], *rest)

    with mock.patch.object(kit_table, "table", table):
        yield


@functools.cache
def views_level0(stance: str, fitted: Fitted | None = None) -> np.ndarray:
    """The view of a level 0 learner that holds the trigger in `stance` after each step (steps x episodes x yaw and
    pitch). `fitted` is the gun whose recoil it has, if not that of its own."""
    config = level0env.Level0Config(
        batch=KICK_EPISODES,
        episode_seconds=STANCE_TICKS * TICK + 2.0,
        knob_ranges=GUN_NO_ERROR,
        guns="aim",
        weapon=attacker_weapons(1)[0],
        crouch=True,
        orders=True,
        map_seeds=1,
        sights=stance == "sights",
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    if fitted is not None:
        from mapgen.sim import level0draw  # noqa: PLC0415

        factors = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
        state = state._replace(recoil_table=level0weapons.episode_recoil(_form_index(fitted), factors))
    assert state.order is not None
    order = state.order._replace(
        sights=jnp.ones(KICK_EPISODES, jnp.bool_) if config.sights else None,
        crouch=jnp.full(KICK_EPISODES, stance == "crouch"),
        prone=jnp.full(KICK_EPISODES, stance == "prone"),
        fire=jnp.ones(KICK_EPISODES, jnp.bool_),
        move_to=jnp.full(KICK_EPISODES, -1, jnp.int32),
        has_move_point=jnp.zeros(KICK_EPISODES, jnp.bool_),
        aim_at=jnp.full(KICK_EPISODES, -1, jnp.int32),
        has_aim_point=jnp.zeros(KICK_EPISODES, jnp.bool_),
    )
    stepper = jax.jit(level0env.step)
    views = []
    hold = idle_intents(KICK_EPISODES)._replace(fire=jnp.ones(KICK_EPISODES, jnp.bool_))
    for _ in range(STANCE_TICKS):
        state = stepper(level0env.with_order(state, order), hold).state
        if stance == TIRED:
            state = state._replace(motors=state.motors._replace(stamina=jnp.zeros_like(state.motors.stamina)))
        views.append(np.stack([np.asarray(state.motors.yaw)[:, 0], np.asarray(state.motors.pitch)[:, 0]], axis=-1))
    return np.stack(views)


def _kicks_level0(stance: str) -> np.ndarray:
    """How far the view of a level 0 learner that holds the trigger in `stance` climbs in each step (steps x episodes,
    degrees). An episode that has ended climbs no more."""
    return np.diff(views_level0(stance)[..., 1], axis=0)


@functools.cache
def views_level1(stance: str, fitted: Fitted | None = None) -> np.ndarray:
    """`views_level0` of level 1's one learner in its default world, or in a world whose drawn kits hold `fitted`."""
    source = yard(sees=True)
    with nullcontext() if fitted is None else every_kit_has(fitted):
        env = level1_env(
            source,
            FLOOR_START,
            owns_view,
            carry=_in_stance(stance),
            sights=stance == "sights",
            drawn_kits=fitted is not None,
            ahead=True,
        )
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    views = []
    for _ in range(STANCE_TICKS):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        if stance == TIRED:
            _empty_bars(env)
        views.append(np.asarray(env.batch.state["view"])[0, 0])
    return np.stack(views)


def _kicks_level1(stance: str) -> np.ndarray:
    """`_kicks_level0` of level 1's learner in its default world."""
    return np.diff(views_level1(stance)[..., 1])


def kick_share(level: str, stance: str) -> float:
    """The kick of a round fired in `stance`, as a share of the same round's standing. Both runs have the same random
    key, so a step in which both fire has the same draws."""
    kicks = {"level0": _kicks_level0, "level1": _kicks_level1}[level]
    standing, other = kicks("stand")[STANCE_TICKS // 2 :], kicks(stance)[STANCE_TICKS // 2 :]
    both = (standing > 0.0) & (other > 0.0)
    assert both.sum() >= 5
    return float(np.median(other[both] / standing[both]))


# Pairs of standing points (viewer, target) on the plain yard: the plateau's edge looking across the yard, the
# plateau's back looking down at the foot of its cliff (the plateau hides it), and across open ground.
SIGHT_PAIRS: tuple[tuple[Point, Point], ...] = (
    ((130.0, 48.0, PLATEAU), (400.0, 48.0, 0.0)),
    ((48.0, 48.0, PLATEAU), (160.0, 48.0, 0.0)),
    ((240.0, 0.0, 0.0), (240.0, 300.0, 0.0)),
)


# Through the door of `door_yard`, and past it.
DOOR_PAIRS: tuple[tuple[Point, Point], ...] = (
    ((192.0, 96.0, 0.0), (288.0, 96.0, 0.0)),
    ((192.0, 192.0, 0.0), (288.0, 192.0, 0.0)),
)


@functools.cache
def door_yard() -> RegionSource:
    """The yard where everyone sees everyone, with a closed door that a player opens on touch."""
    source = yard(sees=True)
    assert source.mesh is not None
    door = SimDoor(1, "door", (232.0, 64.0, 0.0), (248.0, 128.0, 128.0), "touch", False, True, ())
    slab = _box_mesh([(*door.mins, *door.maxs)])
    vertices = np.concatenate([source.mesh.vertices, slab.vertices])
    faces = np.concatenate([source.mesh.faces, slab.faces + len(source.mesh.vertices)])
    return RegionSource(replace(source.sim, doors=(door,)), CollisionMesh(vertices, faces))


LEVELS = ("level0", "level1", "level2")
# The wall across the yard of the door tests, and a window from the floor up in its only doorway.
_WINDOW_WALL, _WINDOW_ROW = 2.5 * SPACING, 1.0 * SPACING
WINDOW = SimDoor(
    1,
    "breakable",
    (_WINDOW_WALL - 1.0, _WINDOW_ROW - 40.0, 0.0),
    (_WINDOW_WALL + 1.0, _WINDOW_ROW + 40.0, 112.0),
    "none",
    False,
    True,
    (),
    glass=True,
)


@functools.cache
def window_yard(*doors: SimDoor) -> RegionSource:
    """The yard of the door tests with `doors` in its doorway, the faces of those of glass marked as glass."""
    from tests.sim.test_door_walk import _source  # noqa: PLC0415

    source = _source(*doors)
    mesh = source.mesh
    assert mesh is not None
    # The boxes of the doors are the last of the mesh, each of 12 faces.
    glass = np.zeros(len(mesh.faces), np.bool_)
    for k, door in enumerate(reversed(doors)):
        end = len(glass) - 12 * k
        glass[end - 12 : end] = door.glass
    return RegionSource(source.sim, CollisionMesh(mesh.vertices, mesh.faces, glass_faces=glass, pane_faces=glass))


@functools.cache
def window_field(*doors: SimDoor) -> HullField:
    """The field of `window_yard` as level 2 builds it, with its breakables."""
    return _field_with_breakables(window_yard(*doors))


def _field_with_breakables(source: RegionSource) -> HullField:
    from mapgen.sim.level0tables import map_world  # noqa: PLC0415

    assert source.mesh is not None
    built = map_world(source.sim, source.mesh).hull_field
    assert built is not None
    return built


def pane_factor(level: str, *, broken: bool) -> float:
    """The share of its damage that a round keeps at `level` behind a window 4 units thick."""
    source = walled_yard(4.0, glass=True, breaks=True)
    with _breakables(broken=broken):
        read = {"level0": wall_factor_level0, "level1": wall_factor_level1, "level2": wall_factor_level2}[level]
        return read(source)


@contextmanager
def _breakables(*, broken: bool) -> Generator[None]:
    """The worlds built inside start with all that breaks broken, or with all of it whole."""
    from unittest import mock  # noqa: PLC0415

    taken = np.float32(np.inf if broken else 0.0)
    real_reset = level0env.reset

    def reset(*args: Any, **more: Any) -> Any:
        state, obs = real_reset(*args, **more)
        return state._replace(breaking_taken=jnp.full_like(state.breaking_taken, taken)), obs

    def with_damage(make: Any) -> Any:
        def made(*args: Any, **more: Any) -> Any:
            env = make(*args, **more)
            shape = env.batch.state["breaking_taken"].shape
            env.batch.state["breaking_taken"] = np.full(shape, taken, np.float32)
            return env

        return made

    names = {name: with_damage(globals()[name]) for name in ("level1_env", "level2_env", "_level1_sight_env")}
    with mock.patch.object(level0env, "reset", reset), mock.patch.dict(globals(), names):
        yield


def window_walk(level: str, *, broken: bool, steps: int = 60) -> float:
    """The furthest x that a bot of `level` reaches when it walks at a window in the only doorway of a wall."""
    return doorway_walk(level, window_yard(WINDOW), window_field(WINDOW), broken=broken, steps=steps)


def window_slide(level: str, gait: Gait, steps: int = 8) -> float:
    """The furthest x that a bot of `level` reaches that slides at the whole window of `window_walk`."""
    source = window_yard(WINDOW)
    _fields[id(source)] = (source, window_field(WINDOW))
    start, goal = (_WINDOW_WALL - 80.0, _WINDOW_ROW, 0.0), (4.0 * SPACING, _WINDOW_ROW, 0.0)
    run = {"level0": run_level0, "level1": run_level1_gait}[level]
    return float(run(source, start, goal, steps, gait=gait).positions[:, 0].max())


def doorway_walk(level: str, source: RegionSource, field: HullField, *, broken: bool, steps: int = 60) -> float:
    """`window_walk` in the yard `source`, whose hull field is `field`."""
    start, goal = (SPACING, _WINDOW_ROW, 0.0), (4.0 * SPACING, _WINDOW_ROW, 0.0)
    # Level 0 cuts its own field from the source.
    _fields[id(source)] = (source, field)
    with _breakables(broken=broken):
        run = {"level0": run_level0, "level1": run_level1, "level2": run_level2}[level]
        return float(run(source, start, goal, steps).positions[:, 0].max())


# A board where the window of `window_yard` is, and two pairs of bots: one with the board between them, one with the
# wall beside it.
BOARD = replace(WINDOW, glass=False)
BOARD_PAIRS: tuple[tuple[Point, Point], ...] = (
    ((_WINDOW_WALL - 48.0, _WINDOW_ROW, 0.0), (_WINDOW_WALL + 48.0, _WINDOW_ROW, 0.0)),
    ((_WINDOW_WALL - 48.0, _WINDOW_ROW + 80.0, 0.0), (_WINDOW_WALL + 48.0, _WINDOW_ROW + 80.0, 0.0)),
)


def board_sight(level: str, *, broken: bool) -> float:
    """The sight code of `BOARD_PAIRS` at `level`."""
    source = window_yard(BOARD)
    _fields[id(source)] = (source, window_field(BOARD))
    with _breakables(broken=broken):
        see = {"level0": sight_level0, "level1": sight_level1, "level2": sight_level2}[level]
        return see(source, BOARD_PAIRS)


# Two bots 60 units apart in one area, in the open.
SAME_AREA_PAIRS: tuple[tuple[Point, Point], ...] = (((258.0, 192.0, 0.0), (318.0, 192.0, 0.0)),)


def _sight_code(seen: list[bool]) -> float:
    """The pairs seen, one bit each, in the order of `SIGHT_PAIRS`."""
    return float(sum(1 << i for i, s in enumerate(seen) if s))


# All of a map of the guard is within this walking distance of the anchor of its region.
WHOLE_MAP = 3000.0
Pairs = Sequence[tuple[Point, Point]]


def sight_level0(source: RegionSource, pairs: Pairs = SIGHT_PAIRS) -> float:
    """Level 0's sight (`level0env._in_sight`) for each of `pairs`, the learner the viewer."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={source.sim.map_name: source},
        region_count=1,
        region_radius=WHOLE_MAP,
        held_out=(),
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    seen = []
    for viewer, target in pairs:
        position = state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(viewer, jnp.float32))
        position = position.at[:, level0env.TARGET].set(jnp.asarray(target, jnp.float32))
        placed = state._replace(
            motors=state.motors._replace(position=position), has_target=jnp.ones_like(state.has_target)
        )
        seen.append(bool(np.asarray(level0env.map_episodes(level0env._in_sight, placed))[0]))
    return _sight_code(seen)


def _batch_sight(batch: Any, first: int, second: int, pairs: Pairs = SIGHT_PAIRS) -> float:
    """The batch's own sight (`JaxBatch.pair_sight`) for each of `pairs`, agent `first` the viewer."""
    from mapgen.sim.jaxbatch import device_tree  # noqa: PLC0415

    seen = []
    for viewer, target in pairs:
        state = dict(batch.state)
        positions = np.asarray(state["positions"]).copy()
        positions[0, first], positions[0, second] = viewer, target
        state["positions"] = positions
        state["eye_z"] = positions[..., 2].copy()
        state["area_index"] = np.asarray(batch.area_at(jnp.asarray(positions))).astype(np.int32)
        sight = jax.vmap(batch.pair_sight, in_axes=(0, None))(device_tree(state), jnp.int32(1))
        seen.append(bool(np.asarray(sight)[0, first, second]))
    return _sight_code(seen)


def _level1_sight_env(source: RegionSource) -> Level1Env:
    """Level 1's world on the region level 0 plays, cut as a training run cuts it."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={source.sim.map_name: source},
        region_count=1,
        region_radius=WHOLE_MAP,
        held_out=(),
    )
    region = config.maps()[0]
    assert isinstance(region, Region)
    sim_map = region_world(region, source)
    tables = explosives.build_tables(sim_map, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    level1 = Level1Config(stage=LEVEL1[0].stage, learners=1, opponents_count=1, rounds=1, episode_seconds=60.0)
    return Level1Env(
        sim_map,
        level1,
        3,
        explosive_tables=tables,
        level0=Level0Plug(scripted_level0),
    )


def sight_level1(source: RegionSource, pairs: Pairs = SIGHT_PAIRS) -> float:
    """Level 1's sight for `pairs`, on the region level 0 plays."""
    return _batch_sight(_level1_sight_env(source).batch, 0, 1, pairs)


def sight_level2(source: RegionSource, pairs: Pairs = SIGHT_PAIRS) -> float:
    """Level 2's sight for `pairs`: a whole map, so the eye line in the hull field alone."""
    first, second = source.sim.areas[:2]
    return _batch_sight(level2_env(source, first.center, second.center).batch, 0, 1, pairs)


# Where the ordered item lies from the bot, view along +x: on the view's line, behind, out of reach, near and
# a little to the side, at the end of the view's reach, too far to the side, and under the bot.
PICKUP_OFFSETS: tuple[Point, ...] = (
    (40.0, 0.0, 0.0),
    (-40.0, 0.0, 0.0),
    (200.0, 0.0, 0.0),
    (20.0, 10.0, 0.0),
    (75.0, 0.0, 0.0),
    (60.0, 60.0, 0.0),
    (0.0, 10.0, 0.0),
)


def _pickup_pitch(offset: Point) -> float:
    """The pitch (degrees) that tips a standing bot's view from its eye down to an item on the floor ahead."""
    from mapgen.model.spawnsafety import EYE_HEIGHT as STAND_EYE  # noqa: PLC0415

    return float(np.degrees(np.arctan2(-(STAND_EYE - 2.0), offset[0]))) if offset[0] > 0 else 0.0


def pickup_level0(offset: Point) -> float:
    """1.0 when level 0's bot, ordered to pick up an item `offset` from it and looking along +x, takes it
    in one step."""
    from mapgen.sim.level0env import LEARNER, Level0Config  # noqa: PLC0415
    from mapgen.sim.level0orderinput import _blank  # noqa: PLC0415

    config = Level0Config(
        batch=1,
        episode_seconds=1.0,
        map_seeds=2,
        orders=True,
        guns="full",
        reward_weights={"path_error": 0.0, "hit": 0.0},
    )
    state = level0env.reset(jax.random.key(3), config)[0]
    motors = state.motors
    point = jax.tree.map(lambda a: a[:, LEARNER], motors).position + jnp.asarray(offset, jnp.float32)
    blank: Any = _blank(jnp.zeros(3, jnp.float32), None)._replace(has_pickup=jnp.bool_(True))
    order = jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)]), blank)._replace(pickup_point=point)
    motors = motors._replace(
        yaw=motors.yaw.at[:, LEARNER].set(0.0), pitch=motors.pitch.at[:, LEARNER].set(_pickup_pitch(offset))
    )
    # The press counts in the step that it is made: no input delay.
    state = level0env.with_order(state, order)._replace(
        motors=motors,
        pickup_search=jnp.full(1, 10.0, jnp.float32),
        decision_noise=jnp.zeros_like(state.decision_noise),
    )
    presses = idle_intents(1)._replace(use=jnp.ones(1, bool))
    return float(np.asarray(level0env.step(state, presses).state.picked)[0])


def pickup_level1(offset: Point) -> float:
    """1.0 when the drops of levels 1 and 2 (`jaxdrops.play_tick`) let a bot that wants an item `offset` from it,
    looking along +x, take it. The bot stands at the origin and its eye is at the standing height."""
    from mapgen.model.spawnsafety import EYE_HEIGHT as STAND_EYE  # noqa: PLC0415
    from mapgen.sim import jaxdrops  # noqa: PLC0415

    state = jaxdrops.initial_items(np.ones((1, 1), bool))
    own = {k: jnp.asarray(v[0]) for k, v in state.items()}
    item = jnp.asarray([offset], jnp.float32)
    own[jaxdrops.ITEM + "kind"] = own[jaxdrops.ITEM + "kind"].at[0].set(jaxdrops.GRENADE)
    own[jaxdrops.ITEM + "pos"] = own[jaxdrops.ITEM + "pos"].at[0].set(item[0])
    own[jaxdrops.ITEM + "count"] = own[jaxdrops.ITEM + "count"].at[0].set(1)
    guns = {
        "kit": jnp.zeros(1, jnp.int32),
        "clip": jnp.zeros(1, jnp.int32),
        "mags": jnp.zeros((1, 1), jnp.int32),
        "estimate": jnp.zeros(1, jnp.float32),
        "burst": jnp.zeros(1, jnp.int32),
        "kind": jnp.zeros(1, jnp.int32),
        "reload": jnp.zeros(1, jnp.float32),
        "wait": jnp.zeros(1, jnp.float32),
        "racked": jnp.ones(1, bool),
        "uncocked": jnp.zeros(1, bool),
    }
    *_, taken = jaxdrops.play_tick(
        own,
        guns,
        jnp.zeros((1, 1), jnp.int32),
        positions=jnp.zeros((1, 3), jnp.float32),
        eyes=jnp.asarray([[0.0, 0.0, STAND_EYE]], jnp.float32),
        view=jnp.asarray([[0.0, _pickup_pitch(offset)]], jnp.float32),
        alive=jnp.ones(1, bool),
        live=jnp.ones(1, bool),
        area=jnp.zeros(1, jnp.int32),
        want=jnp.ones(1, bool),
        draw=jnp.zeros(1, jnp.float32),
        sees_area=jnp.ones((1, 1), bool),
    )
    return float(np.asarray(taken)[0] == jaxdrops.GRENADE)


# A bot at `PICKUP_FROM` is ordered to take a gun 70 units from it: along open ground, and through the wall that stands
# around the yard's far corner.
_CORNER = (SIDE - 1.5) * SPACING
PICKUP_FROM: Point = (_CORNER - 40.0, _CORNER + 40.0, 0.0)
ORDERED_ITEMS: tuple[Point, ...] = ((_CORNER - 110.0, _CORNER + 40.0, 0.0), (_CORNER + 30.0, _CORNER + 40.0, 0.0))
PICKUP_STEPS = 20


def ordered_pickups(level: str) -> float:
    """Which of `ORDERED_ITEMS` the bot takes in 2 s, one bit for each."""
    takes = {"level0": _ordered_level0, "level1": _ordered_level1, "level2": _ordered_level2}[level]
    return _sight_code([takes(item) for item in ORDERED_ITEMS])


def _ordered_level0(item: Point) -> bool:
    from mapgen.sim.level0orderinput import _blank  # noqa: PLC0415
    from mapgen.sim.pickupexam import following_policy  # noqa: PLC0415

    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0, orders=True, guns="full"),
        region_sources={"parity_coop": yard()},
        region_count=1,
        held_out=(),
    )
    state = level0env.reset(jax.random.key(3), config)[0]
    blank: Any = _blank(jnp.asarray(PICKUP_FROM, jnp.float32), None)._replace(has_pickup=jnp.bool_(True))
    order = jax.tree.map(lambda leaf: jnp.asarray(leaf)[None], blank)
    position = state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(PICKUP_FROM, jnp.float32))
    state = state._replace(
        order=order._replace(pickup_point=jnp.asarray([item], jnp.float32)),
        motors=state.motors._replace(position=position),
        pickup_search=jnp.full(1, 10.0, jnp.float32),
    )
    obs = level0env.map_episodes(lambda one: level0env._observe(one, False), state)
    stepper = jax.jit(level0env.step)
    for k in range(PICKUP_STEPS):
        result = stepper(state, following_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
    return bool(np.asarray(state.picked)[0])


def _ordered_in(env: Any, item: Point) -> bool:
    """Whether the first bot of `env`'s batch takes the gun at `item`, which its pickup order names."""
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415
    from mapgen.sim.jaxdrops import FIREARM, ITEM  # noqa: PLC0415
    from mapgen.sim.level0hook import PICKUP_HAS, PICKUP_KIND, PICKUP_POINT  # noqa: PLC0415

    batch = env.batch
    slot = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    items, orders = batch.hook_state[slot], batch.hook_state[0]
    items[ITEM + "kind"][0, 0], items[ITEM + "gun"][0, 0], items[ITEM + "rounds"][0, 0] = FIREARM, 1, 30
    items[ITEM + "pos"][0, 0] = item
    if hasattr(env, "order_pickups"):
        env.order_pickups([[True]], [[item]], [[FIREARM]])
    else:
        orders[PICKUP_HAS][0, 0], orders[PICKUP_KIND][0, 0] = True, FIREARM
        orders[PICKUP_POINT][0, 0] = item
    for _ in range(PICKUP_STEPS):
        batch.step()
        if int(np.asarray(batch.hook_state[slot]["gun_kit"])[0, 0]) == 1:
            return True
    return False


def _ordered_level1(item: Point) -> bool:
    return _ordered_in(level1_env(yard(), PICKUP_FROM, drops=True), item)


def _ordered_level2(item: Point) -> bool:
    env = level2_env(yard(), PICKUP_FROM, PICKUP_FROM, walks=False)
    positions = np.asarray(env.batch.state["positions"]).copy()
    positions[:, 0] = PICKUP_FROM
    env.batch.state["positions"] = positions
    return _ordered_in(env, item)


# What hides a pair beyond walls, one case each: a smoke cloud, a fire and fog, all on the open line of the plain
# yard's third sight pair. Each case lists (viewer, target, hidden): the open pair, then the pair through it.
OBSCURED_VIEWER: Point = (240.0, 0.0, 0.0)
OBSCURED_TARGET: Point = (240.0, 300.0, 0.0)
SMOKE_CENTRE: Point = (240.0, 150.0, 64.0)
SMOKE_RADIUS = 60.0
# The dust of a frag beside the line, `DUST_AGE` seconds after it went off: wide enough to reach the line, which a smoke
# cloud at the same place and age is not.
DUST_CENTRE: Point = (150.0, 150.0, 64.0)
DUST_AGE = 2.0
# Darkness in which nobody sees a target.
BLACK = Darkness(full_light=300.0, miss_dark=1.0)
DENSE_SMOKE = Concealment(miss_per_depth=10.0)
FIRE_CENTRE: Point = (240.0, 150.0, 0.0)
FIRE_RADIUS = 50.0
# A plant and a view brush across the same open line, more than 250 units from the target.
PLANT_RADIUS = 40.0
VIEW_BRUSH = (np.concatenate([np.eye(3), -np.eye(3)]), np.array([280.0, 170.0, 100.0, -200.0, -130.0, 0.0]))
DENSE_PLANT = Concealment(miss_per_depth=10.0)
FOG = (100.0, 200.0, 1.0)  # start, end and density: nothing hidden before 100 units, everything from 200
NEAR_TARGET: Point = (240.0, 80.0, 0.0)
OBSCURANT_TICK = 1
# The kinds that come from `mapgen.sim.foliage`: a plant for our bots and for the game's own, and a view brush.
PLANT_KINDS = ("plant", "stock_plant", "stock_view_brush")


def _veils(kind: str) -> foliage.Veils | None:
    """The plant or the view brush of an obscurant case, as a world's sight field holds it."""
    if kind == "stock_view_brush":
        found = foliage.foliage_of(brushes=[BrushPlanes(*VIEW_BRUSH, np.ones(6, np.bool_))])
    else:
        found = foliage.foliage_of([[*SMOKE_CENTRE, PLANT_RADIUS, 1.0]])
    veils = foliage.cut(found, (-1e4, -1e4, 1e4, 1e4))
    return None if veils is None else foliage.Veils(*(jnp.asarray(x) for x in veils))


def _obscured_pairs(kind: str) -> tuple[tuple[Point, Point], ...]:
    """The pairs of an obscurant case: one it lets through, then one it hides."""
    if kind == "fog":
        return ((OBSCURED_VIEWER, NEAR_TARGET), (OBSCURED_VIEWER, OBSCURED_TARGET))
    return ((OBSCURED_VIEWER, (420.0, 0.0, 0.0)), (OBSCURED_VIEWER, OBSCURED_TARGET))


def lit(source: RegionSource) -> RegionSource:
    """`source` in full light but for the areas around `OBSCURED_TARGET`, which have none."""
    areas = tuple(
        replace(a, light=0.0 if np.hypot(*np.subtract(a.center, OBSCURED_TARGET)[:2]) < 1.5 * SPACING else 1000.0)
        for a in source.sim.areas
    )
    return RegionSource(replace(source.sim, areas=areas), source.mesh)


def _obscurants(kind: str, xp: Any = jnp) -> sightrule.Obscurants:
    if kind in ("smoke", "stock_smoke"):
        until = OBSCURANT_TICK + DEFAULT_SMOKE_LIFE_TICKS // 2
        smoke = sightrule.Smoke(
            xp.asarray([SMOKE_CENTRE], xp.float32), xp.asarray([until]), SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS
        )
        # Our bots miss a target by the depth of the line in the cloud, here at a rate that makes it certain. To a
        # stock bot the cloud is solid.
        viewers = sightrule.Viewers(stock=True) if kind == "stock_smoke" else sightrule.Viewers(cover=DENSE_SMOKE)
        return sightrule.Obscurants(smoke=smoke, viewers=viewers)
    if kind in PLANT_KINDS:
        return sightrule.Obscurants(
            viewers=sightrule.Viewers(stock=kind != "plant", cover=DENSE_PLANT, veils=_veils(kind))
        )
    if kind == "fire":
        fire = sightrule.Fire(
            xp.asarray([FIRE_CENTRE], xp.float32),
            xp.asarray([FIRE_RADIUS], xp.float32),
            xp.asarray([True]),
            xp.zeros(2, bool),
        )
        return sightrule.Obscurants(fire=fire)
    if kind == "darkness":
        return sightrule.Obscurants()  # each level reads the light of its map
    return sightrule.Obscurants(fog=sightrule.Fog(*FOG))


def obscured_level0(source: RegionSource, kind: str) -> float:
    """Level 0's sight (`level0env._in_sight`) through the obscurant `kind`, one bit per pair of `_obscured_pairs`."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
        low_light=BLACK,
        low_light_strength=(1.0, 1.0),
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    seen = []
    for viewer, target in _obscured_pairs(kind):
        position = state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(viewer, jnp.float32))
        position = position.at[:, level0env.TARGET].set(jnp.asarray(target, jnp.float32))
        placed = state._replace(
            motors=state.motors._replace(position=position), has_target=jnp.ones_like(state.has_target)
        )
        look = functools.partial(level0env._in_sight, obscurants=_obscurants(kind), tick=OBSCURANT_TICK)
        seen.append(bool(np.asarray(level0env.map_episodes(look, placed))[0]))
    return _sight_code(seen)


def _obscured_batch(batch: Any, kind: str) -> float:
    """The batch's own sight (`JaxBatch.pair_sight`) through the obscurant `kind`, put in its state as an explosives
    hook or the map puts it, one bit per pair of `_obscured_pairs`; agent 0 the viewer, agent 1 the target."""
    from mapgen.sim.jaxbatch import device_tree  # noqa: PLC0415

    rounds, agents = np.asarray(batch.state["alive"]).shape
    extra: dict[str, Any] = {}
    if kind in ("smoke", "stock_smoke", "stock_dust"):
        if kind == "smoke":
            batch._noise = PositionNoise(concealment=DENSE_SMOKE)
        else:
            batch._stock_viewers = jnp.ones(agents, jnp.bool_)
        batch.smoke_radius, batch.smoke_life_ticks = SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS
        extra["smoke_center"] = np.broadcast_to(np.asarray(SMOKE_CENTRE, np.float32), (rounds, 1, 3)).copy()
        extra["smoke_until"] = np.full((rounds, 1), OBSCURANT_TICK + DEFAULT_SMOKE_LIFE_TICKS // 2, np.int32)
        if kind == "stock_dust":
            row = dust_of("frag", "")
            left = ticks(DUST_ROWS[row].seconds - DUST_AGE)
            extra["smoke_center"][:, 0], extra["smoke_until"][:] = DUST_CENTRE, OBSCURANT_TICK + left
            extra["dust"] = np.full((rounds, 1), row, np.int32)
    elif kind in PLANT_KINDS:
        batch._veils = _veils(kind)
        batch._noise = PositionNoise(concealment=DENSE_PLANT)
        batch._stock_viewers = jnp.full(agents, kind != "plant")
    elif kind == "fire":
        # One fire kind that is at its full radius from the tick it starts and burns for a long time.
        table = (np.array([1000], np.int32), *(np.array([v], np.float32) for v in (1e-6, FIRE_RADIUS, FIRE_RADIUS)))
        batch.fire_sight = tuple(jnp.asarray(t) for t in table)
        extra["fire_start"] = np.zeros((rounds, 1), np.int32)
        extra["fire_kind"] = np.zeros((rounds, 1), np.int32)
        extra["fire_row"] = np.full((rounds, 1), -1, np.int32)  # no item of its own: the values of the kind
        extra["fire_center"] = np.broadcast_to(np.asarray(FIRE_CENTRE, np.float32), (rounds, 1, 3)).copy()
        extra["flame_until"] = np.zeros((rounds, agents, 1), np.int32)
    elif kind == "darkness":
        batch.low_light = BLACK
        extra["low_light_strength"] = np.ones(rounds, np.float32)
    else:
        batch.set_fog(FOG)
    seen = []
    for viewer, target in _obscured_pairs(kind):
        state = {**dict(batch.state), **extra}
        positions = np.asarray(state["positions"]).copy()
        positions[0, 0], positions[0, 1] = viewer, target
        state["positions"] = positions
        state["eye_z"] = positions[..., 2].copy()
        state["area_index"] = np.asarray(batch.area_at(jnp.asarray(positions))).astype(np.int32)
        sight = jax.vmap(batch.pair_sight, in_axes=(0, None))(device_tree(state), jnp.int32(OBSCURANT_TICK))
        seen.append(bool(np.asarray(sight)[0, 0, 1]))
    return _sight_code(seen)


def obscured_level1(source: RegionSource, kind: str) -> float:
    """Level 1's sight through the obscurant `kind`, on the region level 0 plays."""
    return _obscured_batch(_level1_sight_env(source).batch, kind)


def obscured_level2(source: RegionSource, kind: str) -> float:
    """Level 2's sight through the obscurant `kind`, on a whole map."""
    return _obscured_batch(level2_env(source, (0.0, 0.0, PLATEAU), (0.0, 96.0, PLATEAU)).batch, kind)


class Held(NamedTuple):
    """What came of a learner of level 1's world that held the trigger."""

    bullet_punch: float  # degrees that the engagement turns its rounds up off its view
    own_punch: float  # degrees of aim punch in the learner's own recoil state
    lost: Any  # the health that its rounds took from the enemy in each step after the first
    screen_punch: float  # degrees that its view cone is up off its view


def _hook_tree(env: Level1Env, hook: Any, slot: int) -> Any:
    own = env.batch.hook_state[slot]
    return jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])


def own_punch(env: Level1Env) -> float:
    """The aim punch (degrees up) of the gun of the first learner of `env`."""
    hook: Any = env._level0_hook
    return float(np.asarray(_hook_tree(env, hook, env.batch.hooks.index(hook))["recoil"].pitch)[0, 0])


def set_own_punch(env: Level1Env, degrees: float) -> None:
    """Give the learners of `env` this aim punch, as if their last rounds had left it."""
    hook: Any = env._level0_hook
    slot = env.batch.hooks.index(hook)
    tree = _hook_tree(env, hook, slot)
    tree["recoil"] = tree["recoil"]._replace(pitch=np.full_like(np.asarray(tree["recoil"].pitch), degrees))
    env.batch.hook_state[slot].update(zip(hook._names, jax.tree_util.tree_leaves(tree), strict=True))


def face_the_enemy(env: Level1Env, hook: Any, slot: int) -> None:
    """Turn the view of the first learner of each round of `env` onto its enemy."""
    state, tree = env.batch.state, _hook_tree(env, hook, slot)
    line = np.asarray(state["positions"])[:, 1] - np.asarray(state["shot_from"])[:, 0]
    yaw, pitch = np.asarray(tree["motor"].yaw).copy(), np.asarray(tree["motor"].pitch).copy()
    yaw[:, 0] = np.degrees(np.arctan2(line[:, 1], line[:, 0]))
    pitch[:, 0] = np.degrees(np.arctan2(line[:, 2], np.hypot(line[:, 0], line[:, 1])))
    tree["motor"] = tree["motor"]._replace(yaw=yaw, pitch=pitch)
    env.batch.hook_state[slot].update(dict(zip(hook._names, jax.tree_util.tree_leaves(tree), strict=True)))


def hold_level1(
    ticks: int = CLIMB_TICKS, respawn: bool = False, punch_share: float | None = None, kick: float = 1.0
) -> Held:
    """Level 1's learner after `ticks` steps of holding the trigger at an enemy it sees (made unkillable). After the
    first step its view is put on the enemy, and it asks for no turn, so only its recoil moves the view. With
    `respawn`, the learner then comes back to life and plays one more step. `punch_share` sets the share of each kick
    that becomes aim punch, and `kick` scales the kick."""
    source = yard(sees=True)
    # It names no target: the rounds of a bot that aims at one carry its aim error, and then a miss says nothing about
    # recoil.
    env = level1_env(source, FLOOR_START, owns_view, carry=habits(trigger=HELD, blind=True))
    hook: Any = env._level0_hook
    table = hook.recoil_tables
    hook.recoil_tables = table._replace(
        vertical=table.vertical * kick,
        lateral=table.lateral * kick,
        aim_punch=table.aim_punch if punch_share is None else jnp.full_like(table.aim_punch, punch_share),
    )
    _ready_guns(env)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    slot = env.batch.hooks.index(hook)
    lost = []
    for k in range(ticks):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        if k == 0:
            face_the_enemy(env, hook, slot)
        else:
            lost.append(UNKILLABLE - float(np.asarray(env.batch.state["health"])[0, 1]))
    if respawn:
        respawns = np.asarray(env.batch.state["respawns"]).copy()
        respawns[:, 0] += 1
        env.batch.state["respawns"] = respawns
        env.step(stay)
    recoil = _hook_tree(env, hook, slot)["recoil"]
    return Held(
        float(np.asarray(env.batch.state["aim_punch"])[0, 0]),
        float(np.asarray(recoil.pitch)[0, 0]),
        np.asarray(lost),
        float(np.asarray(env.batch.state["screen_punch"])[0, 0]),
    )


def health_reading_level0(health: float) -> float:
    """What level 0 reads as the learner's own health once its falls have cost it `100 - health`, in health points."""
    fall_lost = jnp.asarray([[100.0 - health, 0.0]], jnp.float32)
    return float(np.asarray(level0env._health(fall_lost))[0] * 100.0)


def health_reading_level1(health: float) -> float:
    """What level 1's learner reads as its own health when its health is `health`."""
    env = level1_env(yard(), FLOOR_START)
    env.batch.state["health"][0, 0] = health
    reading = env._body_reading(LEARNER_TEAM)
    return float(np.asarray(reading["health"])[0, 0])


def health_reading_level2(health: float) -> float:
    """What level 2's bot reads as its own health when its health is `health`: its team's observation."""
    from mapgen.sim.jaxbatch import agent_squared_distances, device_tree  # noqa: PLC0415

    env = level2_env(yard(), FLOOR_START, FLOOR_START)
    state = dict(env.batch.state)
    state["health"] = np.asarray(state["health"]).copy()
    state["health"][0, 0] = health
    core = {name: leaf[0] for name, leaf in device_tree(state).items()}
    policies = env.policies
    team = next(iter(policies.teams))
    sight = jnp.eye(core["alive"].shape[0], dtype=jnp.bool_)
    seen = policies.observations(core, sight, 0, team, agent_squared_distances(core["positions"]))
    return float(np.asarray(seen.health)[0])


RACK_STEPS_LIMIT = 100  # longer than any rack time


def rack_measure(rack: float, step: Any) -> float:
    """The rack time `rack` of a spawned gun in seconds, plus 100 for each step the gun is ready after it. `step` plays
    one step with the trigger released and returns the gun's remaining wait."""
    assert rack > TICK, "the gun has no rack time to wait"
    steps = next((n for n in range(1, RACK_STEPS_LIMIT + 1) if step() <= 0.0), RACK_STEPS_LIMIT)
    return float(100.0 * (steps - np.ceil(rack / TICK - 1e-3)) + rack)


def _rack_of(env: Any) -> float:
    """The rack time of the gun agent 0 of `env`'s world holds."""
    engagement: Any = level1_engagement(env)
    held = _held_guns(env)
    return float(np.asarray(engagement._guns.rack)[int(np.asarray(held["gun_kit"])[0, 0])])


def _batch_rack_wait(env: Any, advance: Any) -> float:
    def step() -> float:
        advance()
        return float(_held_guns(env)["gun_wait"][0, 0])

    return rack_measure(_rack_of(env), step)


def rack_wait_level2() -> float:
    """A bot of level 2's world from its spawn, with no enemy in sight. A round of level 2 starts after the game's
    freeze, in which the first draw goes on, so this server has no freeze (`test_spawn_protection.py` plays one)."""
    server = replace(OWNER_SERVER, preround_time=0.0)
    env = level2_env(yard(), FLOOR_START, FLOOR_START, server=server)
    return _batch_rack_wait(env, env.tick)


SEEDED_ROUNDS = 1024
UNHURT = 1e4  # health no round uses up, so a round's whole damage counts


class RoundCase(NamedTuple):
    """Rounds fired at the chest of a standing target in no armour: the gun, the distance, the aim error knob (degrees)
    whether the gun's own spread is played, and the rounds that the gun fires in the one step (its magazine holds no
    more, and its fire cycle must be shorter than a step for a second one). A gun with `upgrades` comes from a drawn
    kit at level 1."""

    weapon: str
    distance: float
    aim_spread: float
    gun_spread: bool
    rounds: int = 1
    upgrades: tuple[str, ...] = ()


@functools.cache
def _draw_batch() -> tuple[Any, Any, Any]:
    """`SEEDED_ROUNDS` episodes of level 0 with a drawn weapon, and its compiled step: one program for every case."""
    config = level0env.Level0Config(
        batch=SEEDED_ROUNDS,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        episode_loadout=True,
        target_health=True,
        weapon_draw=True,
        region_count=1,
        held_out=(),
        region_sources={"parity_coop": yard(sees=True)},
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    return state, level0env.scripted_policy(obs, jax.random.key(0)), jax.jit(level0env.step)


def rounds_level0(case: RoundCase) -> np.ndarray[Any, Any]:
    """The health the `case.rounds` rounds of each of `SEEDED_ROUNDS` learners take in one step of level 0's
    environment. Each learner has just seen the target and looks straight at it, with its gun racked and no perturbed
    stats."""
    from mapgen.sim import level0loadout  # noqa: PLC0415

    state, action, stepper = _draw_batch()
    index = jnp.full(SEEDED_ROUNDS, _form_index((case.weapon, case.upgrades)), jnp.int32)
    factors = jnp.ones_like(state.weapon_factors)
    tables = jax.vmap(level0weapons.episode_guns)(index, factors)
    gun = jax.vmap(level0weapons.gun_start)(tables)
    recoil = jax.vmap(level0weapons.episode_recoil)(index, factors)
    if not case.gun_spread:
        recoil = recoil._replace(spread=jnp.zeros_like(recoil.spread))
    target = jnp.asarray((FLOOR_START[0] + case.distance, *FLOOR_START[1:]), jnp.float32)
    motors = state.motors._replace(
        position=state.motors.position.at[:, 0].set(jnp.asarray(FLOOR_START, jnp.float32)).at[:, 1].set(target),
        yaw=state.motors.yaw.at[:, 0].set(0.0),
        pitch=state.motors.pitch.at[:, 0].set(0.0),
        aim_spread=jnp.full_like(state.motors.aim_spread, case.aim_spread),
    )
    state = state._replace(
        motors=motors,
        drawn_gun_table=tables,
        drawn_recoil_table=recoil,
        weapon_factors=factors,
        gun={
            **gun,
            "wait": jnp.zeros_like(gun["wait"]),
            "racked": jnp.ones_like(gun["racked"]),
            "clip": jnp.full_like(gun["clip"], case.rounds),
        },
        loadout_ammo=index,
        loadout_armour=jnp.full_like(state.loadout_armour, level0loadout.ARMOUR_ITEMS.index("none")),
        has_target=jnp.ones_like(state.has_target),
        target_health=jnp.full_like(state.target_health, UNHURT),
        # The target can stand beyond the yard: the areas alone say that the learner sees it.
        has_hull=jnp.zeros_like(state.has_hull),
        # It keeps its place in the step, on ground that has no end: a round meets the target where the step puts it.
        half_width=jnp.full_like(state.half_width, 1e5),
        target_route=jnp.broadcast_to(target, state.target_route.shape),
        seen_times=state.seen_times.at[:, 0].set(state.time),
        seen_points=state.seen_points.at[:, 0].set(target),
    )
    action = action._replace(
        aim_at=jnp.ones_like(action.aim_at),
        fire=jnp.ones_like(action.fire),
        has_move_point=jnp.zeros_like(action.has_move_point),
        move_to=jnp.full_like(action.move_to, -1),
        view_change=jnp.zeros((SEEDED_ROUNDS, 2), jnp.float32),
    )
    result = stepper(state, action)
    assert (np.asarray(result.info.shots) == case.rounds).all()
    return UNHURT - np.asarray(result.state.target_health)


DUELS = 256
DUEL_DISTANCE = 100.0
DUEL_HEALTH = 5.0  # less than a round of any gun takes
NEVER = 4.0  # seconds until a gun is ready, longer than a step


def _winners(first_died: Any, second_died: Any) -> np.ndarray[Any, Any]:
    """1 for each duel that the first gun wins, -1 for each that the second wins, 0 where nobody dies and 9 where both
    do."""
    first, second = np.asarray(first_died, np.bool_), np.asarray(second_died, np.bool_)
    return np.where(first & second, 9.0, second.astype(np.float64) - first.astype(np.float64))


@functools.cache
def _duel_batch() -> tuple[Any, Any, Any]:
    """`DUELS` episodes of level 0 whose target fires back, and the compiled step."""
    config = level0env.Level0Config(
        batch=DUELS,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        weapon="weapon_m4a1",
        target_health=True,
        target_fires=True,
        falling=True,
        region_count=1,
        held_out=(),
        region_sources={"parity_coop": yard(sees=True)},
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    return state, level0env.scripted_policy(obs, jax.random.key(0)), jax.jit(level0env.step)


def duel_level0(first_ready: float, second_ready: float) -> np.ndarray[Any, Any]:
    """Who wins `DUELS` duels of one step in level 0 (`_winners`): the learner and the target look straight at each
    other, their guns are ready that many seconds into the step, and one round kills."""
    state, action, stepper = _duel_batch()
    here = jnp.asarray(FLOOR_START, jnp.float32)
    there = here + jnp.asarray((DUEL_DISTANCE, 0.0, 0.0), jnp.float32)
    motors = state.motors._replace(
        position=state.motors.position.at[:, 0].set(here).at[:, 1].set(there),
        yaw=state.motors.yaw.at[:, 0].set(0.0).at[:, 1].set(180.0),
        pitch=jnp.zeros_like(state.motors.pitch),
        # The target is ready to fire too: the knobs of the config are the learner's.
        reaction_time=jnp.zeros_like(state.motors.reaction_time),
        aim_spread=jnp.zeros_like(state.motors.aim_spread),
    )

    def ready(gun: dict[str, Any], wait: float) -> dict[str, Any]:
        return {**gun, "wait": jnp.full_like(gun["wait"], wait), "racked": jnp.ones_like(gun["racked"])}

    still = jax.tree.map(jnp.zeros_like, (state.recoil_table, state.target_recoil_table))
    state = state._replace(
        motors=motors,
        gun=ready(state.gun, first_ready),
        target_gun=ready(state.target_gun, second_ready),
        recoil_table=still[0],
        target_recoil_table=still[1],
        has_target=jnp.ones_like(state.has_target),
        target_route=jnp.broadcast_to(there, state.target_route.shape),
        target_sees=jnp.ones_like(state.target_sees),
        target_health=jnp.full_like(state.target_health, DUEL_HEALTH),
        fall_lost=state.fall_lost.at[:, 0].set(hullfield.FALL_FULL_HEALTH - DUEL_HEALTH),
        seen_times=state.seen_times.at[:, 0].set(state.time),
        seen_points=state.seen_points.at[:, 0].set(there),
    )
    action = action._replace(
        aim_at=jnp.ones_like(action.aim_at),
        fire=jnp.ones_like(action.fire),
        has_move_point=jnp.zeros_like(action.has_move_point),
        move_to=jnp.full_like(action.move_to, -1),
        view_change=jnp.zeros((DUELS, 2), jnp.float32),
    )
    result = stepper(state, action)
    return _winners(result.info.taken >= DUEL_HEALTH, result.state.target_health <= 0.0)


def duel_level1(first_ready: float, second_ready: float) -> np.ndarray[Any, Any]:
    """`duel_level0` in level 1's world, by its engagement."""
    from mapgen.sim.jaxguns import agent_tables  # noqa: PLC0415

    env = level1_env(yard(), FLOOR_START)
    engagement: Any = level1_engagement(env)
    tables = agent_tables(engagement._guns, jnp.arange(2))
    tables = tables._replace(spread_tan=jnp.zeros_like(tables.spread_tan))
    core = {name: leaf[0] for name, leaf in env.batch.state.items()}
    places = jnp.asarray([FLOOR_START, (FLOOR_START[0] + DUEL_DISTANCE, *FLOOR_START[1:])], jnp.float32)
    core |= {
        "positions": places,
        "shot_from": places,
        "view": jnp.asarray([[0.0, 0.0], [180.0, 0.0]], jnp.float32),
        "health": jnp.full(2, DUEL_HEALTH, jnp.float32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.zeros((), jnp.bool_),
    }
    at = np.asarray([first_ready, second_ready], np.float32)

    def dies(key: Any) -> Any:
        _, died, *_ = engagement._bullet_hits(
            core,
            {},
            key=key,
            guns={"shots": jnp.asarray(at < NEVER, jnp.int32), "shot_at": jnp.asarray(at), "kit": jnp.arange(2)},
            tables=tables,
            has=jnp.ones(2, jnp.bool_),
            target=jnp.asarray([1, 0], jnp.int32),
            distance=jnp.full(2, DUEL_DISTANCE, jnp.float32),
            walls=jnp.where(jnp.eye(2, dtype=jnp.bool_), jnp.inf, 0.0),
        )
        return died

    died = np.asarray(jax.jit(jax.vmap(dies))(jax.random.split(jax.random.key(5), DUELS)))
    return _winners(died[:, 0], died[:, 1])


def rounds_level1(case: RoundCase) -> np.ndarray[Any, Any]:
    """The health `case.rounds` rounds take, `SEEDED_ROUNDS` times, in level 1's world, by its engagement. The bots hold
    `case.weapon`. With an aim error the shooter is a
    scripted bot, which draws the error for each round. Without one it is a learner looking straight at its target."""
    from unittest import mock  # noqa: PLC0415

    from mapgen.sim import level1env as level1module  # noqa: PLC0415
    from mapgen.sim.jaxguns import agent_tables  # noqa: PLC0415

    rows = jnp.arange(2)
    if case.upgrades:
        with every_kit_has((case.weapon, case.upgrades)):
            env = level1_env(yard(), FLOOR_START, drawn_kits=True)
        # Row 0 is the empty hand.
        rows = jnp.ones(2, jnp.int32)
    else:
        with mock.patch.object(level1module, "attacker_weapons", lambda count: [case.weapon] * count):
            env = level1_env(yard(), FLOOR_START)
    engagement: Any = level1_engagement(env)
    engagement._bullets.aim_spread = jnp.full(2, case.aim_spread, jnp.float32)
    tables = agent_tables(engagement._guns, rows)
    if not case.gun_spread:
        tables = tables._replace(spread_tan=jnp.zeros_like(tables.spread_tan))
    core = {name: leaf[0] for name, leaf in env.batch.state.items()}
    places = jnp.asarray([FLOOR_START, (FLOOR_START[0] + case.distance, *FLOOR_START[1:])], jnp.float32)
    view = jnp.full((2, 2), jnp.nan, jnp.float32)
    core |= {
        "positions": places,
        "shot_from": places,
        "view": view if case.aim_spread > 0.0 else view.at[0].set(0.0),
        "health": jnp.full(2, UNHURT, jnp.float32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.zeros((), jnp.bool_),
    }

    hook = next(h for h in env.batch.hooks if isinstance(h, Level0Hook))
    recoil = jax.tree.map(lambda leaf: leaf[rows[0]], hook.recoil_tables)

    def health_lost(key: Any) -> Any:
        # The hook gives each round of the step the kicks of the rounds before it.
        kicks = kick_between(recoil, jax.random.fold_in(key, 1), level0guns.ROUNDS_PER_STEP)
        after, *_ = engagement._bullet_hits(
            {**core, "kick_between": jnp.asarray(core["kick_between"]).at[0].set(kicks)},
            {},
            key=key,
            guns={"shots": jnp.asarray([case.rounds, 0], jnp.int32), "shot_at": jnp.zeros(2), "kit": rows},
            tables=tables,
            has=jnp.asarray([True, False]),
            target=jnp.asarray([1, 0], jnp.int32),
            distance=jnp.full(2, case.distance, jnp.float32),
            walls=jnp.where(jnp.eye(2, dtype=jnp.bool_), jnp.inf, 0.0),
        )
        return UNHURT - after["health"][1]

    return np.asarray(jax.jit(jax.vmap(health_lost))(jax.random.split(jax.random.key(5), SEEDED_ROUNDS)))


HOLD_DISTANCE = 400.0
HOLD_STEPS = 8
HOLD_ROUNDS = 256


def _corrections(errors: Sequence[Any]) -> np.ndarray[Any, Any]:
    """How often each bot's aim error changed from one step of `errors` (steps of bots x yaw and pitch) to the next."""
    drawn = np.asarray(errors)
    assert (drawn != 0.0).all(), "a bot has no aim error"
    return (drawn[1:] != drawn[:-1]).any(axis=-1).sum(axis=0).astype(np.float64)


def corrections_level0() -> np.ndarray[Any, Any]:
    """How often each of `SEEDED_ROUNDS` learners of level 0 draws its aim error again in `HOLD_STEPS` steps of looking
    at one point `HOLD_DISTANCE` units away."""
    state, action, stepper = _draw_batch()
    start = jnp.asarray(FLOOR_START, jnp.float32)
    state = state._replace(
        motors=state.motors._replace(
            position=state.motors.position.at[:, 0].set(start),
            aim_spread=jnp.full_like(state.motors.aim_spread, 2.0),
        )
    )
    action = action._replace(
        aim_at=jnp.full_like(action.aim_at, -1),
        has_aim_point=jnp.ones_like(action.has_aim_point),
        aim_point=jnp.broadcast_to(start + jnp.asarray((HOLD_DISTANCE, 0.0, 0.0)), action.aim_point.shape),
        fire=jnp.zeros_like(action.fire),
        has_move_point=jnp.zeros_like(action.has_move_point),
        move_to=jnp.full_like(action.move_to, -1),
    )
    errors = []
    for _ in range(HOLD_STEPS + 1):
        result = stepper(state, action)
        assert not np.asarray(result.done).any(), "an episode ended, and the next one draws a new error"
        state = result.state
        errors.append(np.asarray(state.motors.error)[:, 0])
    return _corrections(errors)


def _look_at_a_point(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    point = jnp.asarray((FLOOR_START[0] + HOLD_DISTANCE, *FLOOR_START[1:]), jnp.float32)
    intents = to_intents(order)
    return intents._replace(
        aim_at=jnp.full_like(intents.aim_at, -1),
        has_aim_point=jnp.ones_like(intents.has_aim_point),
        aim_point=point,
        fire=jnp.zeros_like(intents.fire),
    ), carry


def corrections_level1() -> np.ndarray[Any, Any]:
    """`corrections_level0` for the learner of each of `HOLD_ROUNDS` rounds of level 1."""
    source = yard()
    env = level1_env(source, FLOOR_START, _look_at_a_point, rounds=HOLD_ROUNDS)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    hook: Any = env._level0_hook
    slot = env.batch.hooks.index(hook)
    errors = []
    for _ in range(HOLD_STEPS + 1):
        env.step(stay)
        errors.append(np.asarray(_hook_tree(env, hook, slot)["motor"].error)[:, 0])
    return _corrections(errors)
