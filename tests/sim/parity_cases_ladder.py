"""The gun of a bot that leaves a ladder. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.constants import TICK
from mapgen.sim.jaxguns import agent_tables
from mapgen.sim.level1env import Action, no_action
from tests.sim import parity_course as course
from tests.sim import parity_world as world

PLAN = course.Course(
    "ladder_gun", course.course, {"ladder": course.ROUTES["ladder"]}, course.CORNER, course.STEPS
)  # fmt: skip


def _level0() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float]:
    """In each step, whether the learner's move type is the ladder's and what its gun still waits; and its draw."""
    source = PLAN.build()
    config = level0env.Level0Config(
        batch=1,
        episode_seconds=PLAN.steps * TICK + 2.0,
        ladder_training=True,
        falling=True,
        guns="full",
        knob_ranges=world.GUN_NO_ERROR,
        region_sources={source.sim.map_name: source},
        region_count=1,
        region_radius=world.WHOLE_MAP,
        held_out=(),
    )
    state, first = level0env.reset(jax.random.key(3), config)
    start, goal = np.asarray(PLAN.starts()[0], np.float32), np.asarray(PLAN.goals()[0], np.float32)
    route = np.tile(goal, (1, state.route.shape[1], 1))
    route[:, 0] = start
    lengths = np.linalg.norm(np.diff(route, axis=1), axis=2)
    arc = np.concatenate([np.zeros((1, 1)), np.cumsum(lengths, axis=1)], axis=1).astype(np.float32)
    yaw = jnp.broadcast_to(jnp.asarray(PLAN.headings(), jnp.float32)[:, None], state.motors.yaw.shape)
    position = state.motors.position.at[:, level0env.LEARNER].set(jnp.asarray(start))
    state = state._replace(
        motors=state.motors._replace(position=position, yaw=yaw), route=jnp.asarray(route), route_arc=jnp.asarray(arc)
    )

    def walk(now: tuple[Any, Any], key: Any) -> tuple[Any, Any]:
        before = now[0]
        on = jax.vmap(lambda s: level0env._on_ladder(s, level0env.LEARNER), in_axes=(level0env.EPISODE_AXES,))(before)
        action = level0env.walking_policy(now[1], key)
        action = action._replace(move_point=jnp.asarray(goal)[None], view_change=jnp.zeros((1, 2)))
        result = level0env.step(before, action)
        return (result.state, result.observation), (on[0], result.state.gun["wait"][0, 0])

    keys = jax.random.split(jax.random.key(0), PLAN.steps)
    _, (on, wait) = jax.jit(lambda now: jax.lax.scan(walk, now, keys))((state, first))
    table = agent_tables(level0env._gun_table(state), state.gun["kit"][:, 0])
    return np.asarray(on), np.asarray(wait), float(np.asarray(table.draw)[0])


def _level(level: str) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], float]:
    """`_level0` for the learner of level 1 or an attacker of level 2, ordered to the top of the ladder."""
    goals = PLAN.areas(PLAN.goals())
    walkers = np.array([0, 1])
    if level == "level1":
        from mapgen.sim.jaxskills import MOVE_TO, NO_GOAL  # noqa: PLC0415

        env = world.level1_env(PLAN.build(), PLAN.starts()[0], course._walker, rounds=2, opponents="goals")
        course._look_along(PLAN, env)
        base = no_action(1)
        kinds, areas = np.full((2, 1), MOVE_TO, np.int32), np.full((2, 1), goals[0], np.int32)
        order = Action(
            jnp.asarray(kinds),
            jnp.asarray(areas),
            jnp.broadcast_to(base.point, (2, *base.point.shape)),
            jnp.broadcast_to(base.waypoints, (2, *base.waypoints.shape)),
        )
        idle = order._replace(kind=jnp.full((2, 1), NO_GOAL, jnp.int32))
        step = lambda: env.step(order, idle)  # noqa: E731
    else:
        from mapgen.sim.level2env import no_orders  # noqa: PLC0415
        from mapgen.sim.ordercontract import GOAL_TAKE  # noqa: PLC0415

        env = world.level2_env(
            PLAN.build(), PLAN.starts()[0], PLAN.corner, walks=False, zone=goals.tolist(), rounds=2,
            opponent_commanded=True,
        )  # fmt: skip
        orders = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (2, 1)).copy(), no_orders(1))
        area, kind, urgency = orders.area.copy(), orders.goal_kind.copy(), orders.urgency.copy()
        area[:, 0], kind[:], urgency[:] = goals[0], GOAL_TAKE, 1.0
        env.set_orders(orders._replace(area=area, goal_kind=kind, urgency=urgency), side="attack")
        step = env.tick
    course._put(PLAN, env, walkers)
    batch = env.batch
    engagement = next(k for k, state in enumerate(batch.hook_state) if "gun_wait" in state)
    on, wait = [], []
    for _ in range(PLAN.steps):
        step()
        on.append(bool(np.asarray(batch.state["on_ladder"])[0, 0]))
        wait.append(float(np.asarray(batch.hook_state[engagement]["gun_wait"])[0, 0]))
    hook: Any = next(h for h in batch.hooks if hasattr(h, "_guns"))
    table = agent_tables(hook._guns, np.asarray(batch.hook_state[engagement]["gun_kit"])[0])
    return np.asarray(on), np.asarray(wait), float(np.asarray(table.draw)[0])


def draw_after_ladder(level: str) -> float:
    """The seconds by which the gun's wait after the ladder is longer than its draw."""
    on, wait, draw = _level0() if level == "level0" else _level(level)
    assert on.any(), "the bot never got onto the ladder"
    # The first time it leaves the ladder: a walker climbs it again later.
    first = int(np.argmax(on))
    off = first + int(np.argmax(~on[first:]))
    assert off > first, "the bot never got off the ladder"
    assert (wait[off:] <= 1e-6).any(), "the gun is never ready again"
    ready = off + int(np.argmax(wait[off:] <= 1e-6))
    return float((ready - off + 1) * TICK - draw)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "draw_after_ladder": (draw_after_ladder, TICK / 2),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {}
