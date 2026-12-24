"""The "route with an optional drop" cell of the level-1 exam: does level 1 choose its way by what a drop costs?

With `Level1Config.contract` on, the exam adds this cell. It plays a map of this project's own: the learner starts
at the top of a ledge and its goal is the area below it. Two ways lead there: a drop of one edge, and a walk
around it of three. The drop saves time. How much health it costs depends on its height, by the fall rule of the
engine (`mapgen.sim.hullfield.drop_damage`). Three cases are played, with the same seeds:

- `safe_drop`: a drop that costs no health, with a move order to the goal. The rule: the bot takes the drop.
- `damaging_drop`: a drop that costs health, with the same move order. The rule: the bot walks around.
- `ordered_drop`: the same damaging drop, with a take order whose route is the drop. The rule: the bot takes it.

Each round is counted by the way the learner went (it entered a detour area or it did not) and the health it lost
to the fall. The report gives the share of rounds that took each way and the mean health lost, for each case. No
opponent can see the learner on this map, so a fall is the only damage. Every seed is fixed, so the same policy
gives the same bytes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.hullfield import CELL, PAD, HullField, build_field
from mapgen.sim.level1env import LEARNER_TEAM, Level1Config, Level1Env, Level1EnvError, Level1Episode
from mapgen.sim.level1exam import (
    InOneProgram,
    PolicyFactory,
    Task,
    give_orders,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1film import film
from mapgen.sim.level1places import at_trained_size
from mapgen.sim.lowcover import mesh_with_cover
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.regions import Region
from mapgen.sim.settings import GameSettings

ATTACK, DEFEND = 2, 3
START: Final = 1
DETOUR: Final = (2, 3)
GOAL: Final = 4
# Where the opponent holds: a side area off the ledge, on neither the detour nor the drop.
ASIDE: Final = 5
# The height of the ledge in each case: 150 units costs no health, 250 units costs about 45.
SAFE_HEIGHT: Final = 150.0
DAMAGING_HEIGHT: Final = 250.0
# A rule holds when at least this share of the rounds went the right way.
MIN_SHARE: Final = 0.9
# Rounds a case plays: a quarter of them start the learner on the ledge, the rest are not counted.
MIN_ROUNDS: Final = 64
MAX_ROUNDS: Final = 256
STEP_SECONDS: Final = 100.0 / 220.0
SIDE: Final = 100.0
RULES: Final = ("safe_drop_is_taken", "damaging_drop_is_avoided", "ordered_drop_is_taken")
# Where the wall between the ledge and the opponent's area begins: a standing bot has room on both sides of it.
WALL_Y: Final = -32.0
# How deep each area's block reaches under the lowest floor.
BLOCK_DEPTH: Final = 64.0


def _area(ident: int, x: float, y: float, z: float) -> SimArea:
    corners = ((x, y, z), (x + SIDE, y, z), (x + SIDE, y + SIDE, z), (x, y + SIDE, z))
    return SimArea(ident, (x + SIDE / 2, y + SIDE / 2, z), 0, corners, None)


def ledge_map(height: float) -> SimMap:
    """Areas 1 to 4 round a square: 1 on a ledge `height` units above 4, a one-way drop edge from 1 to 4, and a
    walk round by 2 and 3 on the slope between. Area 5 lies beside the ledge, at its height, and joins area 1 only:
    the opponent holds it, off both ways, behind the wall of `ledge_field`. So a fall is the only damage. The map's own
    sight table, for what is seen by area alone, has no area see any area."""
    places = {
        1: (0.0, 0.0, height),
        2: (SIDE, 0.0, height * 2 / 3),
        3: (SIDE, SIDE, height / 3),
        4: (0.0, SIDE, 0.0),
        ASIDE: (0.0, -SIDE, height),
    }
    areas = tuple(_area(i, *places[i]) for i in sorted(places))
    pairs = [(1, 2), (2, 3), (3, 4), (START, ASIDE)]
    walks = [SimEdge(a, b, SIDE, STEP_SECONDS, "walk") for a, b in pairs]
    walks += [SimEdge(b, a, SIDE, STEP_SECONDS, "walk") for a, b in pairs]
    edges = (*walks, SimEdge(START, GOAL, SIDE, STEP_SECONDS, "drop"))

    def centre(area: int) -> tuple[float, float, float]:
        return next(a.center for a in areas if a.id == area)

    stage = SimStage(
        0,
        SimObjective("capture_zone", centre(GOAL), (GOAL,)),
        SimZone("a", ATTACK, (centre(START),), (START,)),
        SimZone("d", DEFEND, (centre(GOAL),), (GOAL,)),
    )
    ids = [a.id for a in areas]
    sim = SimMap("ledge_map", ATTACK, areas, edges, visibility_matrix(ids, {i: [] for i in ids}), (stage,))
    count = len(ids)
    centers = np.array([a.center for a in areas], np.float32)
    blind = Region(sim.map_name, START, tuple(ids), centers, ((),) * count, np.zeros((count, count), np.bool_))
    return replace(sim, ray_visibility=sim.visibility.copy(), region=blind)


def ledge_field(height: float) -> HullField:
    """The hull field of `ledge_map(height)`: a floor of solid blocks, one per field cell. The walk round
    descends in steps lower than a bot's step height by the angle round the middle of the square, so each detour
    area's centre sits at its nav height, and only the edge from the ledge to the goal is a cliff of the full
    height, which a bot falls down as in level 0. A wall across the field hides the opponent's area."""
    side = 2 * SIDE
    count = round(side / CELL)
    # The field also reaches one area south of the ledge, where area 5 lies on a floor of the ledge's height.
    x0, y0 = np.meshgrid(np.arange(count) * CELL, np.arange(count + round(SIDE / CELL)) * CELL - SIDE, indexing="ij")
    cx, cy = x0 + CELL / 2 - SIDE, y0 + CELL / 2 - SIDE
    # The angle round the middle from the ledge's centre (0) by the detour's centres (90 and 180). The floor
    # reaches the goal's height where the detour meets the goal (225), so a bot that falls past the goal's centre
    # still lands on the goal's flat floor.
    turned = (np.degrees(np.arctan2(cy, cx)) + 135.0) % 360.0
    turned = np.where(turned > 315.0, turned - 360.0, turned)
    top = height * np.interp(turned, (0.0, 90.0, 180.0, 225.0), (1.0, 2 / 3, 1 / 3, 0.0))
    top = np.where(y0 < 0.0, height, top)
    boxes = np.stack([x0, y0, np.full_like(x0, -BLOCK_DEPTH), x0 + CELL, y0 + CELL, top], axis=-1).reshape(-1, 6)
    ceiling = height + PAD * 4
    wall = np.array([[-PAD, WALL_Y, -BLOCK_DEPTH, side + PAD, WALL_Y + CELL, ceiling]])
    boxes = np.concatenate([boxes, wall])
    empty = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    mesh = mesh_with_cover(empty, cast("NDArray[np.float64]", boxes))
    box = np.array([-PAD, -SIDE - PAD, side + PAD, side + PAD])
    return build_field(mesh, box, (-BLOCK_DEPTH - PAD, ceiling))


def _config(config: Level1Config, rounds: int) -> Level1Config:
    return replace(config, contract=True, opponents="goals", learners=1, opponents_count=1, rounds=rounds)


def _tables(config: Level1Config, sim_map: SimMap) -> ExplosiveTables | None:
    """The explosive tables of the ledge map when the stage throws: the map has no walls, so the mesh is empty."""
    features = config.stage.features
    if not any(replace(features.explosives, flash=features.flash).enabled()):
        return None
    return build_tables(sim_map, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))


def play_case(
    config: Level1Config,
    policy: PolicyFactory,
    height: float,
    task: Task,
    seed: int,
    *,
    settings: GameSettings,
    holder: PolicyFactory = scripted_benchmark,
) -> dict[str, float]:
    """The rounds of `policy` on `task` on a ledge of `height`: the share that took the drop, the share that
    walked round, and the mean health lost to the fall."""
    sim_map = ledge_map(height)
    knobs = (*skill_knobs("mid", 1, seed), *skill_knobs("mid", 1, seed + 1))
    env = Level1Env(
        sim_map,
        config,
        seed,
        episode=Level1Episode(knobs, settings),
        explosive_tables=_tables(config, sim_map),
        hull_field=ledge_field(height),
    )
    tasks = (task, Task("hold", ASIDE, 0.0))
    give_orders(env, tasks, seed)
    own, enemy = policy(env, tasks[0]), holder(env, tasks[1])
    members = np.asarray(env.batch.team) == LEARNER_TEAM
    # The opponent starts where it holds, so its order crosses neither way and it never meets the learner.
    env.batch.place(
        np.broadcast_to(~members, (config.rounds, members.size)), np.full((config.rounds, members.size), ASIDE)
    )
    start = np.asarray(env.batch.state["health"])[:, members].sum(axis=1)
    # Bots start in areas the seed draws; only the rounds where the learner starts on the ledge are a choice.
    on_ledge = (np.asarray(env.batch.area_ids)[:, members] == START).any(axis=1)
    frames = film(env, (own, enemy), [("core", "area_index"), ("core", "health")]).frames
    ids = env.batch.geometry.ids[frames["area_index"][1:]][..., members]  # T x R x L
    walked, arrived = np.isin(ids, DETOUR).any(axis=(0, 2)), (ids == GOAL).any(axis=(0, 2))
    lost = start - frames["health"][-1][:, members].sum(axis=1)
    if not on_ledge.any():
        raise Level1EnvError(f"no round of {config.rounds} started the learner on the ledge")
    return {
        "rounds": float(on_ledge.sum()),
        "drop_share": float(np.mean((arrived & ~walked)[on_ledge])),
        "detour_share": float(np.mean(walked[on_ledge])),
        "fall_health_lost": float(np.mean(lost[on_ledge])),
    }


def route_choice(
    policy: PolicyFactory,
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
) -> dict[str, Any]:
    """The cell's report: the three cases and the three rules."""
    # The map of this cell is a program of its own in any case, so it holds nobody who does not play.
    policy = policy.player if isinstance(policy, InOneProgram) else policy
    policy, holder = (at_trained_size(p, config) for p in (policy, scripted_benchmark))
    config = _config(config, min(max(games, MIN_ROUNDS), MAX_ROUNDS))
    cases = {
        "safe_drop": (SAFE_HEIGHT, Task("move", GOAL, 0.5)),
        "damaging_drop": (DAMAGING_HEIGHT, Task("move", GOAL, 0.5)),
        "ordered_drop": (DAMAGING_HEIGHT, Task("take", GOAL, 0.5, (START, GOAL))),
    }
    played = {
        name: play_case(config, policy, height, task, seed, settings=settings, holder=holder)
        for name, (height, task) in cases.items()
    }
    return {"cases": played, "rules": rules(played)}


def rules(cases: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
    """The three rules from the shares of the three cases."""
    return {
        RULES[0]: cases["safe_drop"]["drop_share"] >= MIN_SHARE - 1e-9,
        RULES[1]: cases["damaging_drop"]["detour_share"] >= MIN_SHARE - 1e-9,
        RULES[2]: cases["ordered_drop"]["drop_share"] >= MIN_SHARE - 1e-9,
    }
