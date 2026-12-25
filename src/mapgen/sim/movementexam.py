"""The movement exam of the first level-0 sub-stage: can the policy follow a route over every kind of terrain?

Episodes are those of `mapgen.sim.level0env` on regions of the held-out stock maps (or on maps the caller
gives). Each episode has a goal: the point of the route the scripted mover would reach after
`GOAL_FRACTION` of the episode at the pace of its order (full speed without one). The episode reaches its goal when the
bot comes within `REACH_RADIUS` of it; its time is the first such moment, or the whole episode if it never does.
A fall is counted as the health it costs, by the engine's rule (`level0env.StepInfo.fall_health`): a drop that costs
no health costs nothing, whether the route takes it or not.

An episode has a terrain kind: the hardest kind among the edges of the route up to its goal, in the order
ladder, drop, stairs, slope, flat. A walk edge is flat below ``FLAT_RISE` units of height, a slope when its
rise per unit walked is under `STAIRS_GRADE`, and stairs above it; jump edges count as stairs (`mapgen.sim.terrain`).
Episodes are stratified by kind: `Level0Config.terrain_shares` of them start on an edge of each non-flat kind.

The exam reports, for each kind, the episodes, the reach rate, the mean time and the fall rate of a policy,
and how near it stopped to its goal (final and closest distance), so the radius can be judged from data.
The pass rule (`passes`) compares the policy with the scripted mover kind by kind. Everything is a function
of the policy, the maps and the seed.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Final

import jax
import numpy as np

from mapgen.sim import level0env, level0order, ranges, weightmotion
from mapgen.sim.curriculum import (
    FALL_MARGIN,
    LADDER_MIN_EPISODES,
    REACH_MARGIN,
    TERRAIN_KINDS,
    TIME_MARGIN,
)
from mapgen.sim.hullfield import FATAL_DROP, HULL_HALF_WIDTH, SAFE_DROP
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
    SLACK,
    STAND_EYE_HEIGHT,
    slide_distance,
    slide_seconds,
)
from mapgen.sim.level0env import LEARNER, REACH_RADIUS, Level0Config, Policy, within_reach
from mapgen.sim.level0exam import pinned
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.movement import CROUCH_WALK_SPEED, WALK_SPEED
from mapgen.sim.regions import Region
from mapgen.sim.settings import EXAM_LIGHT
from mapgen.sim.terrain import edge_terrain

# Version of the exam's numbers. 2 added the target-blocking numbers (`blocked_rate`, `blocked_time`). 3: a setup drawn
# again keeps its terrain kind, so the ladder share of the exam is the one asked for.
# 4: a ladder fall is a drop below the start and the ladder's ends.
# 5: a ladder link adds its time in whole steps to the route's allowance, so ladder episodes have other lengths
# and goals.
# 6: with orders, the exam adds how well the ordered speed and stance are held and the time over the path.
# 7: with ladder episodes, the exam adds the number of distinct ladders behind them (`ladders_distinct`, and
# `ladders_<map>` for each map) and `ladder_small_sample`.
# 8: an episode with a follow-up order is graded at its last goal, its time counted from the follow-up.
# 9: an on-arrival follow-up is also given when the bot goes past its first goal along the route.
# 10: a fall is the health it costs (`fall_health_<kind>`), not a depth below the route.
# 11: the gaits have a sprint and a crawl of their own.
SCHEMA_VERSION: Final = 11
# A ladder rule judged on fewer distinct ladders than this (over all maps of the exam side) is a too small sample.
LADDER_MIN_DISTINCT: Final = 2
# A step holds the ordered speed when the bot's ground speed is within this share of it.
SPEED_TOLERANCE: Final = 0.15
# The eye height halfway between standing and crouched: a lower eye is a crouched bot.
CROUCH_EYE_MID: Final = (STAND_EYE_HEIGHT + CROUCH_EYE_HEIGHT) / 2.0
# And the one halfway between crouched and prone.
PRONE_EYE_MID: Final = (CROUCH_EYE_HEIGHT + PRONE_EYE_HEIGHT) / 2.0
# The terrain kinds on which the ground speed is the bot's own gait.
WALKED_KINDS: Final = ("flat", "slope", "stairs")
# The ordered gaits of the episodes, as the exam labels them.
GAITS: Final = ("stand_walk", "stand_run", "stand_sprint", "crouch_walk", "crouch_run", "prone")


def gait_label(speed: float, crouch: bool, prone: bool = False) -> str:
    """The label of an ordered speed (after the stance's gait rule) and stance: one of `GAITS`."""
    if prone:
        return "prone"
    if crouch:
        return "crouch_walk" if speed <= CROUCH_WALK_SPEED else "crouch_run"
    if speed > RUN_SPEED:
        return "stand_sprint"
    return "stand_walk" if speed <= WALK_SPEED else "stand_run"


# The target blocks the bot on a step when, within one full step of touching its hull, the bot moved less than this
# share of a full step: a blocked move is cut short, and the bot stands just off the target's hull.
BLOCKED_STEP_SHARE: Final = 0.5
# The target's floor: within a stair step of the bot's.
TOUCH_HEIGHT: Final = 18.0


def target_blocks(
    before: np.ndarray, after: np.ndarray, target: np.ndarray, alive: np.ndarray, *, dt: float
) -> np.ndarray:
    """For each episode (rows of positions, n x 3), whether a living target blocked the learner's step from `before`
    to `after`: the learner ends within one full step of touching the target's hull (`2 * HULL_HALF_WIDTH` apart) on
    the same floor, and moved less than `BLOCKED_STEP_SHARE` of a full step."""
    full = RUN_SPEED * dt
    gap = np.linalg.norm((after - target)[:, :2], axis=-1)
    near = (gap <= 2 * HULL_HALF_WIDTH + full) & (np.abs(after[:, 2] - target[:, 2]) <= TOUCH_HEIGHT)
    moved = np.linalg.norm((after - before)[:, :2], axis=-1)
    blocked: np.ndarray = alive & near & (moved < BLOCKED_STEP_SHARE * full)
    return blocked


def route_terrain(region: Any, areas: list[int]) -> str:
    """The hardest terrain kind among the edges between consecutive `areas` (indices into the map)."""
    kinds = getattr(region, "edge_kinds", {})
    found = {"flat"}
    for a, b in itertools.pairwise(areas):
        if a == b:
            continue
        delta = np.asarray(region.centers[b], float) - np.asarray(region.centers[a], float)
        found.add(edge_terrain(kinds.get((a, b), "walk"), float(delta[2]), float(np.hypot(delta[0], delta[1]))))
    return max(found, key=TERRAIN_KINDS.index)


# The routes with a drop that the fall-health numbers are reported for (`drop_case`).
DROP_CASES: Final = ("safe_drop", "around_drop", "damaging_drop")


def drop_case(region: Any, areas: list[int]) -> str | None:
    """How the route over `areas` meets a drop, or None when it meets none.

    `damaging_drop`: it takes a drop of more than `SAFE_DROP` (and under `FATAL_DROP`, which is no route).
    `around_drop`: it takes no such drop, though a damaging one leaves an area it crosses (the bot may leave the
    route over it). `safe_drop`: it takes a drop of `SAFE_DROP` or less, and no damaging one is on offer."""
    kinds = getattr(region, "edge_kinds", {})
    centers = np.asarray(region.centers, float)
    taken = list(itertools.pairwise(areas))
    walked = {(a, b) for a, b in taken if a != b}
    heights = [centers[a][2] - centers[b][2] for a, b in walked if kinds.get((a, b)) == "drop"]
    if any(SAFE_DROP < h < FATAL_DROP for h in heights):
        return "damaging_drop"
    crossed = set(areas)
    offered = any(
        kind == "drop"
        and a in crossed
        and (a, b) not in walked
        and SAFE_DROP < centers[a][2] - centers[b][2] < FATAL_DROP
        for (a, b), kind in kinds.items()
    )
    if offered:
        return "around_drop"
    return "safe_drop" if any(0.0 < h <= SAFE_DROP for h in heights) else None


def map_label(region: Any) -> str:
    """The name a map's ladders are counted under: a region's stock map, or `micro` for a micro-map."""
    return str(region.map_name) if isinstance(region, Region) else "micro"


def ladder_keys(region: Any, areas: list[int]) -> list[str]:
    """The ladders (the ladder edges, both directions as one) between consecutive `areas`, as `<map>:<x>,<y>,<z>/...`
    from the whole-unit centres of the two areas, so the same ladder has one key in every region around it."""
    kinds = getattr(region, "edge_kinds", {})
    keys: set[str] = set()
    for a, b in itertools.pairwise(areas):
        if a != b and kinds.get((a, b)) == "ladder":
            ends = sorted(",".join(str(round(float(v))) for v in region.centers[i]) for i in (a, b))
            keys.add(f"{map_label(region)}:{ends[0]}/{ends[1]}")
    return sorted(keys)


def _area_walk(region: Any, points: np.ndarray) -> list[int]:
    centers = np.asarray(region.centers, np.float32)
    return [int(np.argmin(np.linalg.norm(centers - p, axis=-1))) for p in points]


def stopping_distances(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From the distance to the goal at each step (steps x episodes): the last one and the smallest one."""
    last = distances.shape[0] - 1 - np.argmax(~np.isnan(distances[::-1]), axis=0)
    return distances[last, np.arange(distances.shape[1])], np.nanmin(distances, axis=0)


def _goal_indices(state: level0env.Level0State) -> np.ndarray:
    """For each episode, the route point its goal lies at or before."""
    goals = np.asarray(level0env.goal_distance(state))
    arc = np.asarray(state.route_arc)
    return np.array([min(int(np.searchsorted(a, g)), len(a) - 1) for a, g in zip(arc, goals, strict=True)])


def terrain_kinds(state: level0env.Level0State, config: Level0Config) -> list[str]:
    """The terrain kind of each episode's route up to its goal (`route_terrain`)."""
    maps, route = config.maps(), np.asarray(state.route)
    ends, ids = _goal_indices(state), np.asarray(state.map_id)
    return [route_terrain(maps[int(m)], _area_walk(maps[int(m)], route[i, : ends[i] + 1])) for i, m in enumerate(ids)]


def play(
    policy: Policy,
    config: Level0Config,
    seed: int,
    arrange: Callable[[level0env.Level0State], level0env.Level0State] | None = None,
) -> list[dict[str, Any]]:
    """One record per episode: terrain `kind`, `reached`, `time`, `fell`, and the distance to the goal at the end
    of the episode (`final_distance`) and at its closest (`closest_distance`). With `bot_collision` it also has the
    steps the target blocked the bot (`blocked_steps`, of the episode's `steps`) and the least horizontal gap
    between the two hulls' centres while the target lived (`target_gap`, None when it never did). `arrange` changes
    the freshly drawn state before the first step (a test puts the target on the route with it)."""
    k_reset, k_policy = jax.random.split(jax.random.key(seed))
    state, obs = level0env.reset(k_reset, config)
    if arrange is not None:
        state = arrange(state)
    lengths = np.asarray(state.steps)
    # The goal lies where the ordered gait reaches in the episode (`level0env.ideal_seconds` is the time that takes).
    goal_distances = np.asarray(level0env.goal_distance(state))
    route = np.asarray(state.route)
    batch = route.shape[0]
    goal_index = _goal_indices(state)
    # An episode with a follow-up order is graded at its last goal, the follow-up's.
    goals = np.asarray(state.goal if state.follow_up is None else state.follow_goal)
    start_distance = np.linalg.norm(goals - np.asarray(state.motors.position)[:, LEARNER], axis=-1)
    maps = config.maps()
    map_ids = np.asarray(state.map_id)
    kinds = terrain_kinds(state, config)
    reached = np.zeros(batch, bool)
    distances = []
    time = lengths * config.dt
    blocked_steps = np.zeros(batch, int)
    gaps = np.full(batch, np.inf)
    before = np.asarray(state.motors.position)[:, LEARNER]
    # The health the learner's falls have cost, up to the end of each episode.
    lost = np.zeros(batch)
    # With orders: per episode the steps counted, those that held the ordered speed and those in the ordered stance.
    tally = np.zeros((3, batch), int) if state.order is not None else None
    for index, k in enumerate(jax.random.split(k_policy, config.steps)):
        # Arrival counts against the goal the step started with, as the reward does: not on the step that gives a
        # follow-up order.
        last_leg = _on_last_leg(state)
        result = level0env.step(state, policy(obs, k))
        state, obs = result.state, result.observation
        position = np.asarray(state.motors.position)[:, LEARNER]
        playing = index < lengths  # an episode's steps past its own length are not scored
        distances.append(np.where(playing, np.linalg.norm(position - goals, axis=-1), np.nan))
        # A bot that passes the last goal before its follow-up order was given has not arrived.
        near = np.asarray(within_reach(position, goals)) & playing & last_leg
        first = near & ~reached
        # The time counts from the order that set the goal (a follow-up's starts when it was given).
        time[first] = (np.asarray(state.time, float) - _leg_starts(state, batch))[first]
        reached |= near
        if config.bot_collision:
            # A step counts while the bot has not arrived and a living target stands against it.
            target = np.asarray(state.motors.position)[:, 1]
            alive = np.asarray(state.has_target)
            touching = target_blocks(before, position, target, alive, dt=config.dt)
            gaps = np.where(
                alive & playing, np.minimum(gaps, np.linalg.norm((position - target)[:, :2], axis=-1)), gaps
            )
            blocked_steps += touching & playing & ~reached
        tally = _count_order_steps(tally, state, before, position, dt=config.dt, counting=playing & ~reached)
        lost += np.where(playing, np.asarray(result.info.fall_health), 0.0)
        before = position
    final, closest = stopping_distances(np.stack(distances))
    order_notes = None if tally is None else _order_notes(state, tally, goal_distances)
    return [
        {
            "kind": kinds[i],
            **(
                {
                    "ladders": ladder_keys(
                        maps[int(map_ids[i])], _area_walk(maps[int(map_ids[i])], route[i, : goal_index[i] + 1])
                    )
                }
                if kinds[i] == "ladder"
                else {}
            ),
            # Only a ladder episode on a region says which side of the real/micro line it is on.
            **({"real_map": True} if kinds[i] == "ladder" and isinstance(maps[int(map_ids[i])], Region) else {}),
            "start_distance": float(start_distance[i]),
            "reached": bool(reached[i]),
            "time": float(time[i]),
            "fell": bool(lost[i] > 0.0),
            "fall_lost": float(lost[i]),
            "final_distance": float(final[i]),
            "closest_distance": float(closest[i]),
            **({} if order_notes is None else order_notes[i]),
            **(
                {
                    "drop_case": drop_case(
                        maps[int(map_ids[i])], _area_walk(maps[int(map_ids[i])], route[i, : goal_index[i] + 1])
                    ),
                }
                if state.fall_lost is not None
                else {}
            ),
            **(
                {
                    "blocked_steps": int(blocked_steps[i]),
                    "steps": int(lengths[i]),
                    "target_gap": None if not np.isfinite(gaps[i]) else float(gaps[i]),
                }
                if config.bot_collision
                else {}
            ),
        }
        for i in range(batch)
    ]


def _on_last_leg(state: level0env.Level0State) -> np.ndarray | bool:
    """Whether each episode's current order is its last: no follow-up order is still to come."""
    if state.follow_up is None:
        return True
    last: np.ndarray = np.asarray(state.follow_up) == level0env.FOLLOW_NONE
    return last


def _leg_starts(state: level0env.Level0State, batch: int) -> np.ndarray:
    """When each episode's current order was given, seconds into the episode: 0 without follow-up orders."""
    if state.leg_start is None:
        return np.zeros(batch)
    return np.asarray(state.leg_start, float)


def _count_order_steps(
    tally: np.ndarray | None,
    state: level0env.Level0State,
    before: np.ndarray,
    after: np.ndarray,
    *,
    dt: float,
    counting: np.ndarray,
) -> np.ndarray | None:
    """`tally` (None for an episode set with no orders) with this step added: the steps counted (`counting`), those that
    held the ordered speed and those in the ordered stance."""
    if tally is None:
        return None
    speed_ok, stance_ok = _held_steps(state, before, after, dt)
    added: np.ndarray = tally + np.stack([counting, counting & speed_ok, counting & stance_ok])
    return added


def _held_steps(
    state: level0env.Level0State, before: np.ndarray, after: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each episode, whether the step from `before` to `after` held the ordered speed (the ground speed within
    `SPEED_TOLERANCE` of it) and whether the bot ended it in the ordered stance. The ordered speed is
    `level0order.ordered_speed`: an order that names no speed asks for a run, so it is still graded on its stance."""
    order = state.order
    ordered_speed = np.asarray(level0order.ordered_speed(order), float)
    ground = np.linalg.norm((after - before)[:, :2], axis=-1) / dt
    speed_ok = np.abs(ground - ordered_speed) <= SPEED_TOLERANCE * ordered_speed
    eye = state.motors.eye
    if eye is None:
        # Without the crouch switch the bot always stands, so only a standing order is held.
        stance_ok = ~np.asarray(order.crouch, bool) & ~_prone(order)
    else:
        height = np.asarray(eye)[:, LEARNER]
        lies = height < PRONE_EYE_MID
        stance_ok = np.where(_prone(order), lies, ~lies & ((height < CROUCH_EYE_MID) == np.asarray(order.crouch, bool)))
    return speed_ok, stance_ok


def _prone(order: level0order.Order) -> np.ndarray:
    """Which orders ask for prone."""
    return np.zeros(np.shape(order.crouch), bool) if order.prone is None else np.asarray(order.prone, bool)


def _order_notes(state: level0env.Level0State, tally: np.ndarray, goal_distances: np.ndarray) -> list[dict[str, Any]]:
    """Per episode with an order: its `gait`, the steps it counted (`order_steps`, from row 0 of `tally`), the steps
    that held the ordered speed (row 1) and stance (row 2), and `ideal_seconds`, the time the ordered gait takes to
    come within reach of the goal (`level0env.ideal_seconds`, the quantity the `time` reward term is graded against)."""
    speeds = np.asarray(level0order.ordered_speed(state.order), float)
    crouch, prone = np.asarray(state.order.crouch, bool), _prone(state.order)
    ideal = np.asarray(level0env.ideal_seconds(state), float)
    return [
        {
            "gait": gait_label(float(speeds[i]), bool(crouch[i]), bool(prone[i])),
            "order_steps": int(tally[0, i]),
            "speed_steps": int(tally[1, i]),
            "stance_steps": int(tally[2, i]),
            "ideal_seconds": float(ideal[i]),
            "goal_distance": float(goal_distances[i]),
        }
        for i in range(len(speeds))
    ]


def scores(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Per terrain kind, `reach_rate_<kind>`, `time_<kind>`, `fall_rate_<kind>` (the share of episodes in which a fall
    cost health), `fall_health_<kind>` (the mean health falls cost an episode), `episodes_<kind>`, the 90th percentile
    of the straight distance from the start to the goal (`start_distance_p90_<kind>`; the route length to the goal
    is the same for every episode, so it says nothing) and the median
    and 90th percentile of the final distance to the goal and the median closest distance, the share of episodes
    in which a target stood against the bot (`blocked_rate`) and the share of their steps (`blocked_time`; both only for
    episodes played with `bot_collision`, with `schema_version`), and the
    same over all episodes with no suffix. A kind with no episode has no entry. `reach_radius` is the radius in
    force. `time_<kind>` averages the reached episodes only and has no entry when none reached."""
    out: dict[str, float] = {}
    # Only episodes played with `bot_collision` record the target's blocking; without it the numbers are as they were.
    with_blocks = any("blocked_steps" in e for e in episodes)
    for name, chosen in [("", episodes), *[(f"_{k}", [e for e in episodes if e["kind"] == k]) for k in TERRAIN_KINDS]]:
        if not chosen:
            continue
        n = len(chosen)
        out[f"reach_rate{name}"] = round(sum(e["reached"] for e in chosen) / n, 4)
        reached = [e for e in chosen if e["reached"]]
        # Unreached episodes run to the time limit, so counting them would only restate the reach rate.
        if reached:
            out[f"time{name}"] = round(sum(e["time"] for e in reached) / len(reached), 4)
        out[f"fall_rate{name}"] = round(sum(e["fell"] for e in chosen) / n, 4)
        out[f"fall_health{name}"] = round(sum(e["fall_lost"] for e in chosen) / n, 4)
        out[f"episodes{name}"] = float(n)
        out[f"start_distance_p90{name}"] = round(float(np.percentile([e["start_distance"] for e in chosen], 90)), 2)
        final = np.array([e["final_distance"] for e in chosen])
        out[f"final_distance{name}"] = round(float(np.median(final)), 2)
        out[f"final_distance_p90{name}"] = round(float(np.percentile(final, 90)), 2)
        out[f"closest_distance{name}"] = round(float(np.median([e["closest_distance"] for e in chosen])), 2)
        if with_blocks:
            out[f"blocked_rate{name}"] = round(sum(e["blocked_steps"] > 0 for e in chosen) / n, 4)
            out[f"blocked_time{name}"] = round(
                sum(e["blocked_steps"] for e in chosen) / max(sum(e["steps"] for e in chosen), 1), 4
            )
    # Ladders on real map regions next to those on micro-maps, reported apart (only when a real one was played).
    if any(e.get("real_map") for e in episodes):
        for suffix, chosen in (
            ("ladder_real", [e for e in episodes if e["kind"] == "ladder" and e.get("real_map")]),
            ("ladder_micro", [e for e in episodes if e["kind"] == "ladder" and not e.get("real_map")]),
        ):
            if chosen:
                out[f"episodes_{suffix}"] = float(len(chosen))
                out[f"reach_rate_{suffix}"] = round(sum(e["reached"] for e in chosen) / len(chosen), 4)
    out.update(_ladder_counts(episodes))
    out.update(_order_scores(episodes))
    out.update(_fall_health_scores(episodes))
    out["reach_radius"] = REACH_RADIUS
    if with_blocks or any("gait" in e or "ladders" in e for e in episodes):
        out["schema_version"] = float(SCHEMA_VERSION)
    ranged = ranges.summarise(
        [ranges.RangeEpisode(e["start_distance"], reached=e["reached"]) for e in episodes if "start_distance" in e],
        0.0,
        hits=False,
        reach=True,
    )
    out.update({k: v for k, v in ranged.items() if v is not None})
    return dict(sorted(out.items()))


def _ladder_counts(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """With ladder episodes: `ladders_distinct`, the number of different ladders they cross over all maps,
    `ladders_<map>` for each map (`map_label`), and `ladder_small_sample`, 1 when there are fewer than
    `LADDER_MIN_DISTINCT` of them: a ladder rule is then judged on too few ladders. Nothing without ladder episodes."""
    keys = {k for e in episodes for k in e.get("ladders", ())}
    if not any(e["kind"] == "ladder" for e in episodes):
        return {}
    out = {"ladders_distinct": float(len(keys)), "ladder_small_sample": float(len(keys) < LADDER_MIN_DISTINCT)}
    for label in sorted({k.split(":", 1)[0] for k in keys}):
        out[f"ladders_{label}"] = float(sum(k.startswith(f"{label}:") for k in keys))
    return out


def _fall_health_scores(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """For episodes played with `falling`: the mean health the learner's falls cost per episode (in health points, 100
    is a full health) on the routes of each `DROP_CASES` entry as `fall_health_<case>`, with `episodes_fall_<case>`
    counting them. A case with no episode has no entry."""
    played = [e for e in episodes if "drop_case" in e]
    out: dict[str, float] = {}
    for case in DROP_CASES:
        chosen = [e for e in played if e["drop_case"] == case]
        if chosen:
            out[f"fall_health_{case}"] = round(sum(e["fall_lost"] for e in chosen) / len(chosen), 4)
            out[f"episodes_fall_{case}"] = float(len(chosen))
    return out


def _order_scores(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """For the episodes with an order: `speed_held` (the share of their steps at the ordered speed), `stance_held`,
    `time_ratio` (the time to the goal over `ideal_seconds`, 1 for a bot that goes exactly as ordered, of the
    episodes that arrived) and `ordered_reach_rate` (the share that arrived), over all of them and for each ordered
    gait (`GAITS`) as `<name>_<gait>`."""
    out: dict[str, float] = {}
    for name, chosen in [("", [e for e in episodes if "gait" in e])] + [
        (f"_{g}", [e for e in episodes if e.get("gait") == g]) for g in GAITS
    ]:
        if not chosen:
            continue
        steps = sum(e["order_steps"] for e in chosen)
        # The ground speed of a fall or a climb is the fall's or the ladder's, not the gait's.
        walked = [e for e in chosen if e["kind"] in WALKED_KINDS]
        if walked:
            out[f"speed_held{name}"] = round(
                sum(e["speed_steps"] for e in walked) / max(sum(e["order_steps"] for e in walked), 1), 4
            )
        out[f"stance_held{name}"] = round(sum(e["stance_steps"] for e in chosen) / max(steps, 1), 4)
        # Only an episode that arrived has a time to compare: one that did not has the whole episode as its time.
        arrived = [e for e in chosen if e["reached"]]
        out[f"ordered_reach_rate{name}"] = round(len(arrived) / len(chosen), 4)
        if arrived:
            out[f"time_ratio{name}"] = round(sum(e["time"] / e["ideal_seconds"] for e in arrived) / len(arrived), 4)
    return out


# How far a slide may stray from the game's for the kit's weight, as a share, and how many seconds its length may
# stray: one level-0 step, as the sampled positions are one step apart.
SLIDE_DISTANCE_TOLERANCE: Final = 0.1
SLIDE_SECONDS_TOLERANCE: Final = 0.1


def slide_scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, float]:
    """The slides `policy` makes on the episodes of `config` (which needs the `slide` switch on, else no bot slides).
    Per episode, the first slide is read from the learner's positions: its distance is how far the bot is from where
    the slide began (horizontally) when the measured slide time has passed, and its seconds are how long the bot took
    to cover 99% of that distance. Reports `slide_started` (the share of episodes with a slide), `slide_distance`
    and `slide_seconds` (means over the slides that ran their whole length), `slide_distance_error` (the mean
    share by which their distances differ from the game's for the kit's weight, `jaxmotor.slide_distance`) and
    `slide_seconds_error` (the same for their lengths in seconds). Without a slide only `slide_started` (0) is
    reported."""
    k_reset, k_policy = jax.random.split(jax.random.key(seed))
    state, obs = level0env.reset(k_reset, config)
    times, positions, starts, origins = [], [], [], []
    for k in jax.random.split(k_policy, config.steps):
        result = level0env.step(state, policy(obs, k))
        state, obs = result.state, result.observation
        motor = jax.tree.map(lambda a: a[:, LEARNER], state.motors)
        times.append(float(np.asarray(state.time)[0]))
        positions.append(np.asarray(motor.position))
        starts.append(np.asarray(motor.slide_since))
        origins.append(np.asarray(motor.slide_origin))
    if state.weight_motion is None:
        curves = np.broadcast_to(weightmotion.curves_at(weightmotion.MAX_WEIGHT), (len(positions[0]), 5))
    else:
        curves = np.asarray(state.weight_motion)
    lengths = slide_seconds(curves[:, 4])
    ways = np.asarray(slide_distance(lengths, curves[:, 3], curves[:, 4]))
    game = np.stack([ways, lengths], axis=-1)
    return _slide_notes(np.array(times), np.stack(positions), np.stack(starts), np.stack(origins), game)


def _slide_notes(
    times: np.ndarray, positions: np.ndarray, starts: np.ndarray, origins: np.ndarray, game: np.ndarray
) -> dict[str, float]:
    """`slide_scores` from the post-step times (steps), positions (steps x episodes x 3), slide start times and slide
    origins (steps x episodes x 3) of a rollout, and the distance and the seconds of the game's slide with each
    episode's kit (episodes x 2)."""
    episodes = positions.shape[1]
    distances: list[float] = []
    seconds: list[float] = []
    distance_errors: list[float] = []
    seconds_errors: list[float] = []
    started = 0
    for i in range(episodes):
        begun = np.flatnonzero(np.isfinite(starts[:, i]))
        if not begun.size:
            continue
        started += 1
        began = float(starts[begun[0], i])
        origin = origins[begun[0], i]
        covered = np.linalg.norm((positions[:, i] - origin)[:, :2], axis=-1)
        done = np.flatnonzero(times >= began + game[i, 1] - SLACK)
        if not done.size:
            continue  # the episode ended inside the slide
        # The step in which the time runs out does not end the slide by what it meets.
        if not np.isfinite(starts[begun[0] : done[0], i]).all():
            continue  # something in its way ended it (`jaxmotor.slide_met`)
        total = float(covered[done[0]])
        reach = np.flatnonzero((times > began) & (covered >= 0.99 * total))
        distances.append(total)
        seconds.append(float(times[reach[0]]) - began)
        distance_errors.append(abs(total - float(game[i, 0])) / float(game[i, 0]))
        seconds_errors.append(abs(seconds[-1] - float(game[i, 1])))
    out = {"slide_started": round(started / max(episodes, 1), 4)}
    if distances:
        out["slide_distance"] = round(float(np.mean(distances)), 4)
        out["slide_seconds"] = round(float(np.mean(seconds)), 4)
        out["slide_distance_error"] = round(float(np.mean(distance_errors)), 4)
        out["slide_seconds_error"] = round(float(np.mean(seconds_errors)), 4)
    return out


def slide_matches_measured(scores: dict[str, float]) -> bool:
    """Whether the slides in `scores` (from `slide_scores`) are the measured one: at least one slide ran its whole
    length, its distance is within `SLIDE_DISTANCE_TOLERANCE` of the game's and its seconds within
    `SLIDE_SECONDS_TOLERANCE`."""
    return (
        "slide_distance_error" in scores
        and scores["slide_distance_error"] <= SLIDE_DISTANCE_TOLERANCE
        and scores["slide_seconds_error"] <= SLIDE_SECONDS_TOLERANCE
    )


# The share of exam episodes that start on a ladder edge with `ladder_training`: for a 256-episode exam the mean is
# well above `LADDER_MIN_EPISODES`.
LADDER_EXAM_SHARE = 0.35


def paired_errors(learner: list[dict[str, Any]], reference: list[dict[str, Any]]) -> dict[str, float]:
    """The standard error of the learner's value minus the reference's, for the reach rate and the health lost to falls
    of each terrain kind (from the difference in each episode, which both played) and for the time to the goal. The
    times are means over the episodes each bot reached, which are not the same ones, so their error is that of two
    separate means."""
    out: dict[str, float] = {}
    pairs = list(zip(learner, reference, strict=True))
    for name, chosen in [("", pairs), *[(f"_{k}", [p for p in pairs if p[0]["kind"] == k]) for k in TERRAIN_KINDS]]:
        if len(chosen) < 2:
            continue
        for key, field in (("reach_rate", "reached"), ("fall_health", "fall_lost")):
            gap = np.array([float(a[field]) - float(b[field]) for a, b in chosen])
            out[f"{key}{name}"] = float(gap.std(ddof=1) / np.sqrt(gap.size))
        times = [np.array([e["time"] for e in side if e["reached"]]) for side in zip(*chosen, strict=True)]
        if min(t.size for t in times) > 1:
            out[f"time{name}"] = float(np.sqrt(sum(t.var(ddof=1) / t.size for t in times)))
    return out


def exam_config(
    training: Level0Config, maps: tuple[Any, ...] | None = None, batch: int = 128, *, holdout: bool = True
) -> Level0Config:
    """The exam configuration: hold-out maps (or `maps`), mid skill, the training episode length."""
    mid = {name: ((lo + hi) / 2.0,) * 2 for name, (lo, hi) in training.knob_ranges.items()}
    config = replace(
        training,
        holdout=holdout,
        draw_server_values=False,
        batch=batch,
        knob_ranges=mid,
        skill_ranges={name: pinned(name, "mid", *ends) for name, ends in training.skill_ranges.items()},
        fixed_maps=maps,
        goal_ranges=True,
        low_light_strength=EXAM_LIGHT,
    )
    if training.ladder_training:
        # Ladder episodes are sampled like the other non-flat kinds, so the exam has enough of them to judge.
        config = replace(config, terrain_shares={**training.terrain_shares, "ladder": LADDER_EXAM_SHARE})
    return config


def sit(
    policy: Policy,
    training: Level0Config,
    seed: int,
    maps: tuple[Any, ...] | None = None,
    *,
    holdout: bool = True,
) -> dict[str, float]:
    """The scores of `policy` on the hold-out maps (or the training maps), or on `maps`. The batch is the
    training configuration's."""
    return scores(sit_episodes(policy, training, seed, maps, holdout=holdout))


def sit_episodes(
    policy: Policy,
    training: Level0Config,
    seed: int,
    maps: tuple[Any, ...] | None = None,
    *,
    holdout: bool = True,
) -> list[dict[str, Any]]:
    """The episodes `sit` scores."""
    return play(policy, exam_config(training, maps, training.batch, holdout=holdout), seed)


__all__ = [
    "DROP_CASES",
    "FALL_MARGIN",
    "LADDER_EXAM_SHARE",
    "LADDER_MIN_DISTINCT",
    "LADDER_MIN_EPISODES",
    "REACH_MARGIN",
    "SCHEMA_VERSION",
    "TERRAIN_KINDS",
    "TIME_MARGIN",
    "edge_terrain",
    "exam_config",
    "paired_errors",
    "play",
    "route_terrain",
    "scores",
    "sit",
    "sit_episodes",
    "slide_matches_measured",
    "slide_scores",
    "terrain_kinds",
]
