"""One fixed situation, played in each simulator world: level 0's environment, level 1's world (`JaxBatch` with
`Level0Hook`) and level 2's world (`Level2Env`). Each `run_*` function returns the same `Trace`, so a test can compare
what the three worlds do with the same map, start and goal.

The map is built in code: a yard of nav areas on a collision mesh with a plateau, steps and, on request, a ladder."""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, level0env
from mapgen.sim import sight as sightrule
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import PAD, HullField, build_field
from mapgen.sim.jaxguns import gun_state, gun_tables
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0hook import Level0Switches, scripted_level0
from mapgen.sim.level1env import Action, Level0Plug, Level1Config, Level1Env, no_action
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regionmap import region_sim_map
from mapgen.sim.regions import Region, RegionSource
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
    """What one world did over a situation: the learner's position after each step (steps x 3) and the health it
    had lost by then (steps)."""

    positions: np.ndarray[Any, Any]
    lost: np.ndarray[Any, Any]

    def walked(self, start: Point) -> float:
        """The flat distance from `start` to the last position."""
        return float(np.linalg.norm(self.positions[-1, :2] - np.asarray(start[:2])))

    def height(self) -> float:
        return float(self.positions[-1, 2])


def yard(top: float = PLATEAU, *, ladder: bool = False, stairs: bool = False, sees: bool = False) -> RegionSource:
    """A `SIDE` x `SIDE` yard whose first two columns stand on a plateau `top` high. The plateau meets the ground
    with a drop; with `stairs` a flight of steps joins them instead; with `ladder` a ladder link joins them and the
    plateau ends short of it."""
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
    plateau_end = LADDER_EDGE if ladder else EDGE
    if stairs:
        count = round(top / STEP_RISE)
        plateau_end = EDGE - (count - 1) * STEP_RUN
        # Step m is m * STEP_RISE high and reaches STEP_RUN further out than step m + 1.
        boxes += [(-200.0, -200.0, 0.0, EDGE - (m - 1) * STEP_RUN, far, m * STEP_RISE) for m in range(1, count)]
    boxes.append((-200.0, -200.0, 0.0, plateau_end, far, top))
    if not sees:
        # Walls around the far corner, where the enemy stands: the sight of a world without the area matrix (level
        # 2's eye line alone) does not see the learner through them either.
        corner = (SIDE - 1.5) * SPACING
        boxes += [
            (corner - 8.0, corner - 8.0, 0.0, corner, far, top + 100.0),
            (corner - 8.0, corner - 8.0, 0.0, far, corner, top + 100.0),
        ]
    return RegionSource(replace(nav, ray_visibility=nav.visibility), _box_mesh(boxes))


def nearest_area(source: RegionSource, point: Point) -> int:
    """The id of the area whose centre is nearest `point` (in x, y and z)."""
    centers = np.asarray([a.center for a in source.sim.areas], np.float64)
    return int(source.sim.areas[int(np.argmin(np.linalg.norm(centers - np.asarray(point), axis=1)))].id)


def center_of(source: RegionSource, point: Point) -> Point:
    """The centre of the area nearest `point`: the place both worlds are asked to walk to."""
    area = source.sim.areas[nearest_area(source, point)]
    return (float(area.center[0]), float(area.center[1]), float(area.center[2]))


def field_of(source: RegionSource) -> HullField:
    corners = np.asarray([c for a in source.sim.areas for c in a.corners], np.float64)
    box = np.concatenate([corners[:, :2].min(axis=0) - PAD, corners[:, :2].max(axis=0) + PAD])
    span = (float(corners[:, 2].min()) - 4 * PAD, float(corners[:, 2].max()) + 4 * PAD)
    assert source.mesh is not None
    return build_field(source.mesh, box, span)


def run_level0(
    source: RegionSource, start: Point, goal: Point, steps: int, *, ladder: bool = False, across: bool = False
) -> Trace:
    """The learner of level 0's environment walking from `start` to `goal`, with a target parked out of the way."""
    config = replace(
        level0env.Level0Config(batch=2, episode_seconds=steps * TICK + 2.0, falling=True, ladder_training=ladder),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    position = state.motors.position.at[:, 0].set(jnp.asarray(start, jnp.float32))
    # A bot mounts a ladder only when its route takes it to the area across it, so the learner's route runs from the
    # area of the start to the area of the goal, as the order of level 1's learner does.
    route = np.tile(np.asarray(center_of(source, goal), np.float32), (state.route.shape[1], 1))
    route[0] = center_of(source, start)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]).astype(np.float32)
    # The learner looks along its walk and does not turn to its target during it: its view is random at reset, and a
    # walk across the view is slower.
    heading = np.asarray(goal, np.float64)[:2] - np.asarray(start, np.float64)[:2]
    yaw = jnp.full(state.motors.yaw.shape, np.degrees(np.arctan2(heading[1], heading[0])) + 90.0 * across, jnp.float32)
    state = state._replace(
        motors=state.motors._replace(
            position=position, yaw=yaw, reaction_time=jnp.full(yaw.shape, steps * TICK + 1.0, jnp.float32)
        ),
        route=jnp.tile(jnp.asarray(route), (2, 1, 1)),
        route_arc=jnp.tile(jnp.asarray(arc), (2, 1)),
    )
    stepper = jax.jit(level0env.step)
    positions, lost = [], []
    for k in range(steps):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.asarray(goal, jnp.float32), (2, 1)))
        if across:
            action = action._replace(view_change=jnp.zeros((2, 2), jnp.float32))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        positions.append(np.asarray(state.motors.position)[0, 0])
        lost.append(float(np.asarray(state.fall_lost)[0, 0]))
    return Trace(np.asarray(positions), np.asarray(lost))


def level1_env(
    source: RegionSource,
    start: Point,
    level0: Any = scripted_level0,
    *,
    switches: Level0Switches | None = None,
    weapon_spread: bool = False,
    field: HullField | None = None,
) -> Level1Env:
    """A level-1 world of one learner and one standing opponent on `source`, the learner moved to `start`. `field` is
    the hull field of `source`, built here unless given."""
    nav = source.sim
    ids = tuple(a.id for a in nav.areas)
    region = Region(
        "parity", ids[0], ids, np.zeros((len(ids), 3), np.float32), ((),) * len(ids), np.eye(len(ids), dtype=np.bool_)
    )
    sim_map = region_sim_map(nav, region)
    tables = explosives.build_tables(sim_map, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    config = Level1Config(
        stage=LEVEL1[0].stage,
        learners=1,
        opponents_count=1,
        rounds=1,
        episode_seconds=60.0,
        weapon_spread=weapon_spread,
    )
    env = Level1Env(
        sim_map,
        config,
        3,
        explosive_tables=tables,
        level0=Level0Plug(level0, switches=Level0Switches() if switches is None else switches),
        hull_field=field_of(source) if field is None else field,
    )
    far = np.asarray(env.batch.state["positions"]).copy()
    far[:, 0] = np.asarray(start, np.float32)
    far[:, 1] = np.asarray((SIDE * SPACING, SIDE * SPACING, 0.0), np.float32)
    env.batch.state["positions"] = far
    env.batch.state["shot_from"] = far.copy()
    return env


def move_to_area(env: Level1Env, area: int) -> Action:
    """The action that sends every learner of `env` to `area`."""
    from mapgen.sim.jaxskills import MOVE_TO  # noqa: PLC0415

    base = no_action(env.learners)
    return Action(
        jnp.full((1, env.learners), MOVE_TO, jnp.int32),
        jnp.full((1, env.learners), area, jnp.int32),
        jnp.broadcast_to(base.point, (1, *base.point.shape)),
        jnp.broadcast_to(base.waypoints, (1, *base.waypoints.shape)),
    )


def run_level1(source: RegionSource, start: Point, goal: Point, steps: int) -> Trace:
    """The learner of level 1's world walking from `start` to the area of `goal` under a `MOVE_TO` goal."""
    env = level1_env(source, start)
    goto = move_to_area(env, nearest_area(source, goal))
    positions, lost = [], []
    for _ in range(steps):
        env.step(goto)
        positions.append(np.asarray(env.batch.positions)[0, 0].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, 0]))
    return Trace(np.asarray(positions), np.asarray(lost))


def run_level1_across(source: RegionSource, start: Point, goal: Point, steps: int) -> Trace:
    """`run_level1` for a learner whose level 0 keeps its view (a view change of zero) at a right angle to the walk."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    def hold_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(view_change=jnp.zeros(2, jnp.float32)), carry

    env = level1_env(source, start, hold_view)
    heading = np.asarray(goal, np.float64)[:2] - np.asarray(start, np.float64)[:2]
    env.batch.state["view"][0, 0] = (np.degrees(np.arctan2(heading[1], heading[0])) + 90.0, 0.0)
    goto = move_to_area(env, nearest_area(source, goal))
    positions, lost = [], []
    for _ in range(steps):
        env.step(goto)
        positions.append(np.asarray(env.batch.positions)[0, 0].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, 0]))
    return Trace(np.asarray(positions), np.asarray(lost))


def level2_env(source: RegionSource, start: Point, goal: Point, side: str = "attack") -> Any:
    """Level 2's world with one bot of `side` spawned in the area of `start`, ordered aggressively to the area of `goal`
    by its commander. The enemy stands in the far corner."""
    from mapgen.sim.level2env import (  # noqa: PLC0415
        UTILITY_NONE,
        Level2Config,
        Level2Env,
        Orders,
    )
    from mapgen.sim.map import SimObjective, SimStage, SimZone  # noqa: PLC0415
    from mapgen.sim.ordercontract import GOAL_TAKE  # noqa: PLC0415
    from tests.sim.test_level2env import ONE  # noqa: PLC0415

    nav = source.sim
    origin, target, other = nearest_area(source, start), nearest_area(source, goal), SIDE * SIDE - 1
    attack, defend = (origin, other) if side == "attack" else (other, origin)

    def centre(area: int) -> Point:
        return tuple(float(x) for x in nav.areas[area].center)  # ty: ignore[invalid-explicit-return]

    stage = SimStage(
        0,
        SimObjective("capture_zone", centre(target), (target,)),
        SimZone("attack", 2, (centre(attack),), (attack,)),
        SimZone("defend", 3, (centre(defend),), (defend,)),
    )
    env = Level2Env(
        replace(nav, attacking_team=2, stages=(stage,)),
        Level2Config(stage=ONE, attackers=1, defenders=1, rounds=1, learner=side),  # ty: ignore[invalid-argument-type]
        3,
        hull_field=field_of(source),
    )

    def one(value: float, dtype: Any) -> Any:
        return jnp.full((1, 1), value, dtype)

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


def run_level2(source: RegionSource, start: Point, goal: Point, steps: int, side: str = "attack") -> Trace:
    """The bot of `side` in level 2's world walking from the area of `start` to the area of `goal`."""
    env = level2_env(source, start, goal, side)
    bot = 0 if side == "attack" else 1
    positions, lost = [], []
    for _ in range(steps):
        env.tick()
        positions.append(np.asarray(env.batch.positions)[0, bot].copy())
        lost.append(100.0 - float(np.asarray(env.batch.state["health"])[0, bot]))
    return Trace(np.asarray(positions), np.asarray(lost))


WEAPON = "weapon_m4a1"
SHOT_DISTANCE = 400.0
SHOT_YAW_DEGREES = 0.6
FLOOR_START: Point = (192.0, 0.0, 0.0)


def shot_level0(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The health a learner's round takes from a standing target in `armour` in level 0: the round lands
    `yaw_degrees` to the side of the chest, at `distance` units."""
    from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

    model = hit_model(WEAPON, armour=armour)
    return float(landing_damage(model, yaw_degrees, 0.0, distance)[1])


def side_shot_level0(yaw_degrees: float, armour: str) -> float:
    """The health a learner's round takes from a standing target in `armour`, turned a quarter turn, in level 0:
    `yaw_degrees` off the aim point. The shooter looks along +x and the target along +y."""
    from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

    model = hit_model(WEAPON, armour=armour)._replace(facing=jnp.float32(90.0))
    return float(landing_damage(model, yaw_degrees, 0.0, SHOT_DISTANCE, 0.0)[1])


def side_shot_level1(yaw_degrees: float, armour: str) -> float:
    """The same round in level 1's world: the target's motor publishes its facing."""
    return _shot_in(level1_env(yard(), FLOOR_START), armour, yaw_degrees, SHOT_DISTANCE, target_yaw=90.0)


def side_shot_level2(yaw_degrees: float, armour: str) -> float:
    """The same round in level 2's world."""
    return _shot_in(level2_env(yard(), FLOOR_START, FLOOR_START), armour, yaw_degrees, SHOT_DISTANCE, target_yaw=90.0)


def disc_level0(yaw_degrees: float, distance: float) -> float:
    """1.0 when a round `yaw_degrees` to the side of the aim point hits in level 0 with no hit model: the round
    lands inside the disc that the hit box makes at `distance`."""
    from mapgen.sim.jaxmotor import hit_box_offset  # noqa: PLC0415

    return float(hit_box_offset(yaw_degrees, 0.0, distance) <= 1.0)


def level1_engagement(env: Level1Env) -> Any:
    """The `JaxEngagement` hook of a level-1 world."""
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    return next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))


def shot_level1(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The same round in level 1's world, by the world's own `JaxEngagement._bullet_hits`."""
    return _shot_in(level1_env(yard(), FLOOR_START), armour, yaw_degrees, distance)


def shot_level2(armour: str, yaw_degrees: float = SHOT_YAW_DEGREES, distance: float = SHOT_DISTANCE) -> float:
    """The same round in level 2's world (the attacker shoots the defender), by its own engagement."""
    return _shot_in(level2_env(yard(), FLOOR_START, FLOOR_START), armour, yaw_degrees, distance)


def _shot_in(env: Any, armour: str, yaw_degrees: float, distance: float, target_yaw: float | None = None) -> float:
    """The health agent 0's round takes from agent 1 in `env`'s engagement: the shooter's view is `yaw_degrees` off the
    line to the target, as a motor-driven shooter's view carries its aim, and the target's armour factor is the one
    its engagement gives it. With `target_yaw` the target's body faces that way (degrees); without it the round reads
    the front map on its own axes, as `shot_level0` does. Only the inputs of the hit are fixed: who fires, the distance
    and the (zero) weapon spread."""
    from types import SimpleNamespace  # noqa: PLC0415

    from mapgen.sim import bullet_damage  # noqa: PLC0415
    from mapgen.sim.armour import group_factor  # noqa: PLC0415
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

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
        guns={"shots": jnp.asarray([1, 0], jnp.int32)},
        tables=SimpleNamespace(spread_tan=jnp.zeros(2, jnp.float32), pellets=jnp.ones(2, jnp.int32)),
        has=jnp.asarray([True, False]),
        target=jnp.asarray([1, 0], jnp.int32),
        distance=jnp.full(2, distance, jnp.float32),
    )
    return 100.0 - float(after["health"][1])


ASK_DEGREES = 30.0


def pitch_level0(ticks: int = 40) -> float:
    """The pitch, in degrees, of a learner of level 0's environment that asks its motor to turn the view up by
    `ASK_DEGREES` every step, after `ticks` steps."""
    config = replace(level0env.Level0Config(batch=2, episode_seconds=ticks * TICK + 2.0), region_count=1, held_out=())
    config = replace(config, region_sources={"parity_coop": yard()})
    state, obs = level0env.reset(jax.random.key(3), config)
    stepper = jax.jit(level0env.step)
    for k in range(ticks):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(view_change=jnp.tile(jnp.asarray([0.0, ASK_DEGREES], jnp.float32), (2, 1)))
        result = stepper(state, action)
        state, obs = result.state, result.observation
    return float(np.asarray(state.motors.pitch)[0, 0])


def pitch_level1(ticks: int = 40) -> float:
    """The pitch of a learner in level 1's world whose level 0 asks for the same view change every step, after
    `ticks` steps of the world."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    def look_up(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(view_change=jnp.asarray([0.0, ASK_DEGREES], jnp.float32)), carry

    source = yard()
    env = level1_env(source, FLOOR_START, look_up)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    for _ in range(ticks):
        env.step(stay)
    return float(np.asarray(env.batch.state["view"])[0, 0, 1])


def run_level1_opponent(source: RegionSource, start: Point, goal: Point, steps: int) -> Trace:
    """The opponent of level 1's world, a scripted bot, walking from `start` to the centre of the area of `goal` on a
    walk of the policies' next-hop table (the way a scripted team's policy sends it), the learner standing in the far
    corner. A route the host sets ends on entering the area, and a bot with no walk stays where it stands."""
    env = level1_env(source, start)
    batch = env.batch
    places = np.asarray(batch.state["positions"]).copy()
    places[:, 0], places[:, 1] = places[:, 1].copy(), np.asarray(start, np.float32)
    batch.state["positions"] = places
    batch.state["shot_from"] = places.copy()
    batch.state["area_index"] = np.asarray(batch.area_at(jnp.asarray(places)))
    area = nearest_area(source, goal)
    positions, lost = [], []
    for _ in range(steps):
        batch.state["walk"][0, 1] = batch.geometry.index[area]
        batch.state["goal"][0, 1] = batch.geometry.index[area]
        env.step(move_to_area(env, nearest_area(source, (SIDE * SPACING, SIDE * SPACING, 0.0))))
        positions.append(np.asarray(batch.positions)[0, 1].copy())
        lost.append(100.0 - float(np.asarray(batch.state["health"])[0, 1]))
    return Trace(np.asarray(positions), np.asarray(lost))


class GunTrace(NamedTuple):
    """The learner's gun after each step: the rounds in the clip, the reload under way (`jaxguns.NONE` for none), the
    bot's estimate of its clip and the rounds in the spare magazines."""

    clip: np.ndarray[Any, Any]
    kind: np.ndarray[Any, Any]
    estimate: np.ndarray[Any, Any]
    spares: np.ndarray[Any, Any]


GUN_NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def _gun_trace(rows: list[tuple[Any, Any, Any, Any]]) -> GunTrace:
    return GunTrace(*(np.asarray(column, np.float64) for column in zip(*rows, strict=True)))


def run_gun_level0(gun: Gun, steps: int, *, reload_when_dry: bool = True) -> GunTrace:
    """Level 0's learner holding the trigger with `gun`. It asks for a reload when its own count says the gun is
    empty, or never."""
    config = level0env.Level0Config(
        batch=2, episode_seconds=steps * TICK + 2.0, knob_ranges=GUN_NO_ERROR, guns="full", gun=gun, map_seeds=1
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    stepper = jax.jit(level0env.step)
    rows = []
    for k in range(steps):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        dry = (obs.ammo_estimate < 0.5) & ~jnp.asarray(obs.reloading, jnp.bool_) if reload_when_dry else False
        action = action._replace(fire=jnp.ones_like(action.fire), reload=jnp.zeros_like(action.reload) | dry)
        result = stepper(state, action)
        state, obs = result.state, result.observation
        g = state.gun
        rows.append((g["clip"][0, 0], g["kind"][0, 0], g["estimate"][0, 0], g["mags"][0, 0].sum()))
    return _gun_trace(rows)


def _held_guns(env: Level1Env) -> dict[str, Any]:
    return next(s for s in env.batch.hook_state if "gun_clip" in s)


def run_gun_level1(gun: Gun, steps: int, *, reload_when_dry: bool = True) -> GunTrace:
    """The learner of level 1's world, holding the trigger with `gun` at an enemy it sees (made unkillable, so the
    round goes on), asking for a reload as level 0's learner does."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    def hold_trigger(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params
        dry = (own.ammo_estimate < 0.5) & ~own.reloading if reload_when_dry else jnp.bool_(False)
        return to_intents(order)._replace(fire=jnp.bool_(True), reload=dry), carry

    source = yard(sees=True)
    env = level1_env(source, FLOOR_START, hold_trigger)
    engagement = level1_engagement(env)
    tables = gun_tables([gun, gun])
    engagement._guns = tables
    held = _held_guns(env)
    # The engagement keeps the burst fields only for a catalogue with a burst gun; this one has the gun asked for.
    for name, value in gun_state([gun, gun], tables, 1, bursting=True).items():
        if "gun_" + name in held or name in ("queue", "held"):
            held["gun_" + name] = jnp.asarray(value)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    rows = []
    for _ in range(steps):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = 1e6
        env.batch.state["health"] = health
        env.step(stay)
        held = _held_guns(env)
        rows.append(
            (held["gun_clip"][0, 0], held["gun_kind"][0, 0], held["gun_estimate"][0, 0], held["gun_mags"][0, 0].sum())
        )
    return _gun_trace(rows)


CLIMB_TICKS = 12
CLIMB_EPISODES = 8
# Health that no burst takes away, small enough that a 32-bit float still holds the loss of one round.
UNKILLABLE = 1e5


def _hold_level0(ticks: int, *, spread: bool = True) -> tuple[Any, Any, Any]:
    """The state of `CLIMB_EPISODES` level 0 episodes after `ticks` steps of holding the trigger and asking for no
    turn, with the view pitch and the clip they started from."""
    weapon = attacker_weapons(1)[0]
    config = level0env.Level0Config(
        batch=CLIMB_EPISODES,
        episode_seconds=ticks * TICK + 2.0,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        weapon=weapon,
        map_seeds=1,
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    if not spread:
        state = state._replace(recoil_table=state.recoil_table._replace(spread=jnp.float32(0.0)))
    stepper = jax.jit(level0env.step)
    start = np.asarray(state.motors.pitch)[:, 0]
    clip = np.asarray(state.gun["clip"])[:, 0]
    for k in range(ticks):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(
            fire=jnp.ones_like(action.fire), view_change=jnp.zeros((CLIMB_EPISODES, 2), jnp.float32)
        )
        result = stepper(state, action)
        state, obs = result.state, result.observation
    return state, start, clip


def climb_level0(ticks: int = CLIMB_TICKS) -> float:
    """The mean degrees that the view of a level 0 learner climbs for each round it fires, over `ticks` steps of
    holding the trigger and asking for no turn, in `CLIMB_EPISODES` episodes."""
    state, start, clip = _hold_level0(ticks)
    fired = clip - np.asarray(state.gun["clip"])[:, 0]
    return float(np.sum(np.asarray(state.motors.pitch)[:, 0] - start) / np.sum(fired))


def punch_level0(ticks: int = CLIMB_TICKS) -> float:
    """The mean degrees that the rounds of a level 0 learner leave above its view after `ticks` steps of holding the
    trigger with a weapon of no spread."""
    state, _, _ = _hold_level0(ticks, spread=False)
    assert np.asarray(state.recoil.pitch).min() > 0.0
    return float(np.mean(np.asarray(state.motors.punch)[:, 0, 1]))


@functools.cache
def _open_yard() -> tuple[RegionSource, HullField]:
    """The yard whose areas see each other, and its hull field: envs over one field can share their compiled ticks."""
    source = yard(sees=True)
    return source, field_of(source)


def _hold_trigger(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    return to_intents(order)._replace(fire=jnp.bool_(True), view_change=jnp.zeros(2, jnp.float32)), carry


def climb_level1(ticks: int = CLIMB_TICKS) -> float:
    """The degrees that the view of a learner in level 1's world climbs for each round it fires, over `ticks` steps of
    holding the trigger at an enemy it sees (made unkillable, so the trigger stays held) and asking for no turn."""
    source, field = _open_yard()
    env = level1_env(source, FLOOR_START, _hold_trigger, field=field)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    start, fired = 0.0, 0
    for k in range(ticks + 1):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = 1e6
        env.batch.state["health"] = health
        env.step(stay)
        if k == 0:
            # The view is not set before the first step.
            start = float(np.asarray(env.batch.state["view"])[0, 0, 1])
        if k < ticks:
            # The last step's rounds have not kicked the view yet.
            fired += int(np.asarray(env.batch.state["shots_fired"])[0, 0])
    return (float(np.asarray(env.batch.state["view"])[0, 0, 1]) - start) / max(fired, 1)


LEAN_TICKS = 20


def _leaned_start(position: Any, shot: Any) -> float:
    """How far a shot starts from the bot's position: the distance in the plane and the height, combined."""
    return float(np.linalg.norm(np.asarray(shot) - np.asarray(position)))


def lean_level0(crouched: bool, lean: int = 1, ticks: int = LEAN_TICKS) -> float:
    """How far a learner of level 0's environment that holds a lean (`lean`: -1 left, 1 right) moves its shot start from
    its position, after `ticks` steps."""
    from mapgen.sim.level0env import leaned_points  # noqa: PLC0415

    config = replace(level0env.Level0Config(batch=2, episode_seconds=ticks * TICK + 2.0, lean=True), region_count=1)
    config = replace(config, region_sources={"parity_coop": yard()}, held_out=())
    state, obs = level0env.reset(jax.random.key(3), config)
    stepper = jax.jit(level0env.step)
    for k in range(ticks):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(
            lean=jnp.full(action.fire.shape, lean, jnp.int32),
            crouch=jnp.full(action.fire.shape, crouched, jnp.bool_),
            move_point=jnp.tile(jnp.asarray(FLOOR_START, jnp.float32), (2, 1)),
        )
        result = stepper(state, action)
        state, obs = result.state, result.observation
    motor = jax.tree.map(lambda leaf: leaf[0, 0], state.motors)
    shot, _ = leaned_points(motor)
    return _leaned_start(motor.position, shot)


def lean_level1(crouched: bool, lean: int = 1, ticks: int = LEAN_TICKS) -> float:
    """The same hold of a lean by a learner in level 1's world, read from where the world starts its rounds."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    def hold_lean(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(lean=jnp.int32(lean), crouch=jnp.bool_(crouched)), carry

    source = yard()
    env = level1_env(source, FLOOR_START, hold_lean, switches=Level0Switches(lean=True))
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    for _ in range(ticks):
        env.step(stay)
    return _leaned_start(np.asarray(env.batch.positions)[0, 0], np.asarray(env.batch.state["shot_from"])[0, 0])


# Pairs of standing points (viewer, target) on the plain yard: the plateau's edge looking across the yard, the
# plateau's back looking down at the foot of its cliff (the plateau hides it), and across open ground.
SIGHT_PAIRS: tuple[tuple[Point, Point], ...] = (
    ((130.0, 48.0, PLATEAU), (400.0, 48.0, 0.0)),
    ((48.0, 48.0, PLATEAU), (160.0, 48.0, 0.0)),
    ((240.0, 0.0, 0.0), (240.0, 300.0, 0.0)),
)


def _sight_code(seen: list[bool]) -> float:
    """The pairs seen, one bit each, in the order of `SIGHT_PAIRS`."""
    return float(sum(1 << i for i, s in enumerate(seen) if s))


def sight_level0(source: RegionSource) -> float:
    """Level 0's sight (`level0env._in_sight`) for each of `SIGHT_PAIRS`, the learner the viewer."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    seen = []
    for viewer, target in SIGHT_PAIRS:
        position = state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(viewer, jnp.float32))
        position = position.at[:, level0env.TARGET].set(jnp.asarray(target, jnp.float32))
        placed = state._replace(
            motors=state.motors._replace(position=position), has_target=jnp.ones_like(state.has_target)
        )
        seen.append(bool(np.asarray(level0env.map_episodes(level0env._in_sight, placed))[0]))
    return _sight_code(seen)


def _batch_sight(batch: Any, first: int, second: int) -> float:
    """The batch's own sight (`JaxBatch.pair_sight`) for each of `SIGHT_PAIRS`, agent `first` the viewer."""
    from mapgen.sim.jaxbatch import device_tree  # noqa: PLC0415

    seen = []
    for viewer, target in SIGHT_PAIRS:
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
    """Level 1's world on the region level 0 plays, with its cast table."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    region = config.maps()[0]
    assert isinstance(region, Region)
    sim_map = region_sim_map(source.sim, region)
    tables = explosives.build_tables(sim_map, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    level1 = Level1Config(stage=LEVEL1[0].stage, learners=1, opponents_count=1, rounds=1, episode_seconds=60.0)
    return Level1Env(
        sim_map,
        level1,
        3,
        explosive_tables=tables,
        level0=Level0Plug(scripted_level0),
        hull_field=field_of(source),
        region=region,
    )


def sight_level1(source: RegionSource) -> float:
    """Level 1's sight for `SIGHT_PAIRS`, on the region level 0 plays, with its cast table."""
    return _batch_sight(_level1_sight_env(source).batch, 0, 1)


def sight_level2(source: RegionSource) -> float:
    """Level 2's sight for `SIGHT_PAIRS`: a whole map, so the eye line in the hull field alone."""
    env = level2_env(source, (0.0, 0.0, PLATEAU), (0.0, 96.0, PLATEAU))
    return _batch_sight(env.batch, 0, 1)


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
    state = state._replace(order=order, motors=motors, pickup_search=jnp.full(1, 10.0, jnp.float32))
    return float(np.asarray(level0env.step(state, idle_intents(1)).state.picked)[0])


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


# What hides a pair beyond walls, one case each: a smoke cloud, a fire and fog, all on the open line of the plain
# yard's third sight pair. Each case lists (viewer, target, hidden): the open pair, then the pair through it.
OBSCURED_VIEWER: Point = (240.0, 0.0, 0.0)
OBSCURED_TARGET: Point = (240.0, 300.0, 0.0)
SMOKE_CENTRE: Point = (240.0, 150.0, 64.0)
SMOKE_RADIUS = 60.0
FIRE_CENTRE: Point = (240.0, 150.0, 0.0)
FIRE_RADIUS = 50.0
FOG = (100.0, 200.0, 1.0)  # start, end and density: nothing hidden before 100 units, everything from 200
NEAR_TARGET: Point = (240.0, 80.0, 0.0)
OBSCURANT_TICK = 1


def _obscured_pairs(kind: str) -> tuple[tuple[Point, Point], ...]:
    """The pairs of an obscurant case: one it lets through, then one it hides."""
    if kind == "fog":
        return ((OBSCURED_VIEWER, NEAR_TARGET), (OBSCURED_VIEWER, OBSCURED_TARGET))
    return ((OBSCURED_VIEWER, (420.0, 0.0, 0.0)), (OBSCURED_VIEWER, OBSCURED_TARGET))


def _obscurants(kind: str, xp: Any = jnp) -> sightrule.Obscurants:
    if kind == "smoke":
        until = OBSCURANT_TICK + DEFAULT_SMOKE_LIFE_TICKS // 2
        smoke = sightrule.Smoke(
            xp.asarray([SMOKE_CENTRE], xp.float32), xp.asarray([until]), SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS
        )
        return sightrule.Obscurants(smoke=smoke)
    if kind == "fire":
        fire = sightrule.Fire(
            xp.asarray([FIRE_CENTRE], xp.float32),
            xp.asarray([FIRE_RADIUS], xp.float32),
            xp.asarray([True]),
            xp.zeros(2, bool),
        )
        return sightrule.Obscurants(fire=fire)
    return sightrule.Obscurants(fog=sightrule.Fog(*FOG))


def obscured_level0(source: RegionSource, kind: str) -> float:
    """Level 0's sight (`level0env._in_sight`) through the obscurant `kind`, one bit per pair of `_obscured_pairs`."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=10.0),
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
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
    if kind == "smoke":
        batch.smoke_radius, batch.smoke_life_ticks = SMOKE_RADIUS, DEFAULT_SMOKE_LIFE_TICKS
        extra["smoke_center"] = np.broadcast_to(np.asarray(SMOKE_CENTRE, np.float32), (rounds, 1, 3)).copy()
        extra["smoke_until"] = np.full((rounds, 1), OBSCURANT_TICK + DEFAULT_SMOKE_LIFE_TICKS // 2, np.int32)
    elif kind == "fire":
        # One fire kind that is at its full radius from the tick it starts and burns for a long time.
        table = (np.array([1000], np.int32), *(np.array([v], np.float32) for v in (1e-6, FIRE_RADIUS, FIRE_RADIUS)))
        batch.fire_sight = tuple(jnp.asarray(t) for t in table)
        extra["fire_start"] = np.zeros((rounds, 1), np.int32)
        extra["fire_kind"] = np.zeros((rounds, 1), np.int32)
        extra["fire_center"] = np.broadcast_to(np.asarray(FIRE_CENTRE, np.float32), (rounds, 1, 3)).copy()
        extra["flame_until"] = np.zeros((rounds, agents, 1), np.int32)
    else:
        batch._fog = FOG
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


def _hook_tree(env: Level1Env, hook: Any, slot: int) -> Any:
    own = env.batch.hook_state[slot]
    return jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])


def _face_the_enemy(env: Level1Env, hook: Any, slot: int) -> None:
    """Turn the view of `env`'s learner onto its enemy."""
    state, tree = env.batch.state, _hook_tree(env, hook, slot)
    line = np.asarray(state["positions"])[0, 1] - np.asarray(state["shot_from"])[0, 0]
    yaw, pitch = np.asarray(tree["motor"].yaw).copy(), np.asarray(tree["motor"].pitch).copy()
    yaw[0, 0] = np.degrees(np.arctan2(line[1], line[0]))
    pitch[0, 0] = np.degrees(np.arctan2(line[2], np.hypot(line[0], line[1])))
    tree["motor"] = tree["motor"]._replace(yaw=yaw, pitch=pitch)
    env.batch.hook_state[slot].update(dict(zip(hook._names, jax.tree_util.tree_leaves(tree), strict=True)))


def hold_level1(
    ticks: int = CLIMB_TICKS, respawn: bool = False, punch_share: float | None = None, kick: float = 1.0
) -> Held:
    """Level 1's learner after `ticks` steps of holding the trigger at an enemy it sees (made unkillable). After the
    first step its view is put on the enemy, and it asks for no turn, so only its recoil moves the view. With
    `respawn`, the learner then comes back to life and plays one more step. `punch_share` sets the share of each kick
    that becomes aim punch, and `kick` scales the kick."""
    source, field = _open_yard()
    # The recoil table is a constant of the compiled tick, and envs over one level 0 can share that tick. So a run with
    # a changed table gets a level 0 of its own.
    changed = punch_share is not None or kick != 1.0
    level0 = functools.partial(_hold_trigger) if changed else _hold_trigger
    env = level1_env(source, FLOOR_START, level0, field=field)
    hook: Any = env._level0_hook
    table = hook.recoil_tables
    hook.recoil_tables = table._replace(
        vertical=table.vertical * kick,
        lateral=table.lateral * kick,
        aim_punch=table.aim_punch if punch_share is None else jnp.full_like(table.aim_punch, punch_share),
    )
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    slot = env.batch.hooks.index(hook)
    lost = []
    for k in range(ticks):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        if k == 0:
            _face_the_enemy(env, hook, slot)
        else:
            lost.append(UNKILLABLE - float(np.asarray(env.batch.state["health"])[0, 1]))
    if respawn:
        respawns = np.asarray(env.batch.state["respawns"]).copy()
        respawns[:, 0] += 1
        env.batch.state["respawns"] = respawns
        env.step(stay)
    recoil = _hook_tree(env, hook, slot)["recoil"]
    return Held(
        float(np.asarray(env.batch.state["aim_punch"])[0, 0]), float(np.asarray(recoil.pitch)[0, 0]), np.asarray(lost)
    )


def punch_level1() -> float:
    """The degrees that the rounds of level 1's learner leave above its view after a held burst, without the spread."""
    return hold_level1().bullet_punch


def health_reading_level0(health: float) -> float:
    """What level 0 reads as the learner's own health once its falls have cost it `100 - health`, in health points."""
    fall_lost = jnp.asarray([[100.0 - health, 0.0]], jnp.float32)
    return float(np.asarray(level0env._health(fall_lost))[0] * 100.0)


def health_reading_level1(health: float) -> float:
    """What level 1's learner reads as its own health when its health is `health`."""
    env = level1_env(yard(), FLOOR_START)
    env.batch.state["health"][0, 0] = health
    reading = env._health_reading(np.asarray([0]), np.ones((1, 1), np.bool_))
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


def _rack_measure(rack: float, step: Any) -> float:
    """How many steps after its rack time of `rack` seconds a spawned gun is ready. `step` plays one step with the
    trigger released and returns the gun's remaining wait."""
    assert rack > TICK, "the gun has no rack time to wait"
    steps = next((n for n in range(1, RACK_STEPS_LIMIT + 1) if step() <= 0.0), RACK_STEPS_LIMIT)
    return float(steps - np.ceil(rack / TICK - 1e-3))


def rack_wait_level0() -> float:
    """Level 0's learner, with the weapon draw, from its spawn."""
    config = level0env.Level0Config(
        batch=2,
        episode_seconds=RACK_STEPS_LIMIT * TICK,
        knob_ranges=GUN_NO_ERROR,
        guns="full",
        episode_loadout=True,
        target_health=True,
        weapon_draw=True,
        map_seeds=1,
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    stepper = jax.jit(level0env.step)
    rack = float(np.asarray(state.gun["wait"])[0, 0])
    assert rack == pytest.approx(float(np.ravel(state.gun_table.rack)[0]))
    keys = itertools.count()

    def step() -> float:
        nonlocal state, obs
        action = level0env.scripted_policy(obs, jax.random.key(next(keys)))
        result = stepper(state, action._replace(fire=jnp.zeros_like(action.fire)))
        state, obs = result.state, result.observation
        return float(state.gun["wait"][0, 0])

    return _rack_measure(rack, step)


def _rack_of(env: Any) -> float:
    """The rack time of the gun agent 0 of `env`'s world holds."""
    engagement: Any = level1_engagement(env)
    held = _held_guns(env)
    return float(np.asarray(engagement._guns.rack)[int(np.asarray(held["gun_kit"])[0, 0])])


def _batch_rack_wait(env: Any, advance: Any) -> float:
    def step() -> float:
        advance()
        return float(_held_guns(env)["gun_wait"][0, 0])

    return _rack_measure(_rack_of(env), step)


def rack_wait_level1() -> float:
    """The learner of level 1's world from its spawn, with no enemy in sight."""
    source = yard()
    env = level1_env(source, FLOOR_START)
    stay = move_to_area(env, nearest_area(source, FLOOR_START))
    return _batch_rack_wait(env, lambda: env.step(stay))


def rack_wait_level2() -> float:
    """A bot of level 2's world from its spawn, with no enemy in sight."""
    env = level2_env(yard(), FLOOR_START, FLOOR_START)
    return _batch_rack_wait(env, env.tick)


SEEDED_ROUNDS = 1024
UNHURT = 1e4  # health no round uses up, so a round's whole damage counts


class RoundCase(NamedTuple):
    """Rounds fired at the chest of a standing target in no armour: the gun, the distance, the aim error knob (degrees)
    and whether the gun's own spread is played."""

    weapon: str
    distance: float
    aim_spread: float
    gun_spread: bool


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
    """The health the first round of each of `SEEDED_ROUNDS` learners takes in one step of level 0's environment. Each
    learner has just seen the target and looks straight at it, with its gun racked and no perturbed stats."""
    from mapgen.sim import level0loadout, level0weapons  # noqa: PLC0415

    state, action, stepper = _draw_batch()
    index = jnp.full(SEEDED_ROUNDS, level0weapons.catalogue_index(case.weapon), jnp.int32)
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
        gun={**gun, "wait": jnp.zeros_like(gun["wait"]), "racked": jnp.ones_like(gun["racked"])},
        loadout_ammo=index,
        loadout_armour=jnp.full_like(state.loadout_armour, level0loadout.ARMOUR_ITEMS.index("none")),
        has_target=jnp.ones_like(state.has_target),
        target_health=jnp.full_like(state.target_health, UNHURT),
        # The target can stand beyond the yard: the areas alone say that the learner sees it.
        has_hull=jnp.zeros_like(state.has_hull),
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
    return UNHURT - np.asarray(stepper(state, action).state.target_health)


def rounds_level1(case: RoundCase) -> np.ndarray[Any, Any]:
    """The health each of `SEEDED_ROUNDS` rounds takes in level 1's world, by its engagement. The bots hold
    `case.weapon` and the guns have their spread (`Level1Config.weapon_spread`). With an aim error the shooter is a
    scripted bot, which draws the error for each round. Without one it is a learner looking straight at its target."""
    from unittest import mock  # noqa: PLC0415

    from mapgen.sim import level1env as level1module  # noqa: PLC0415
    from mapgen.sim.jaxguns import agent_tables  # noqa: PLC0415

    with mock.patch.object(level1module, "attacker_weapons", lambda count: [case.weapon] * count):
        env = level1_env(yard(), FLOOR_START, weapon_spread=True)
    engagement: Any = level1_engagement(env)
    engagement._bullets.aim_spread = jnp.full(2, case.aim_spread, jnp.float32)
    tables = agent_tables(engagement._guns, jnp.arange(2))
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

    def health_lost(key: Any) -> Any:
        after, *_ = engagement._bullet_hits(
            core,
            {},
            key=key,
            guns={"shots": jnp.asarray([1, 0], jnp.int32)},
            tables=tables,
            has=jnp.asarray([True, False]),
            target=jnp.asarray([1, 0], jnp.int32),
            distance=jnp.full(2, case.distance, jnp.float32),
        )
        return UNHURT - after["health"][1]

    return np.asarray(jax.jit(jax.vmap(health_lost))(jax.random.split(jax.random.key(5), SEEDED_ROUNDS)))
