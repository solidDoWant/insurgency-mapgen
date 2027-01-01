"""Level 1 skills as a pure JAX function: a goal and the observations of a team in, level-0 intents out.

This is `mapgen.sim.team_skills.SkillBrain` for one team in one round, with the same rules: the goals
(follow a route, move, hold an angle, clear a room, fall back), the reaction time that is never below the
engagement model's, the `SHARE_DELAY` before a teammate's sighting is known, and decisions made
`DECISION_NOISE` seconds early or late with the last intent kept between them. `jax.vmap` plays it over
rounds. The numbers are a `JaxSkillParams` pytree, so a checkpoint's arrays can replace them. The draws
come from the key, so JAX's numbers differ from the NumPy generator's.

A goal is a `Goals` pytree of P rows. One health trigger of `SkillBrain` is not here: the skills do not
read the health of the array observations (`mapgen.sim.policy.TeamObservations`), so a bot never falls back
by itself; a `FALL_BACK` goal from the commander is played.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim._jaxmotor_kinematics import PEEK, PIE_CORNER, SLACK, IntentArrays, idle_intents, scripted_reload
from mapgen.sim.limits import DECISION_NOISE, MIN_REACTION, RUN_SPEED, SHARE_DELAY
from mapgen.sim.policy import DECISION_STEP, TeamObservations, new_lives
from mapgen.sim.skill_params import BOUNDS, SkillParams
from mapgen.sim.team_skills import SIGHT_MEMORY

NO_GOAL, MOVE_TO, FOLLOW_ROUTE, HOLD_ANGLE, FALL_BACK, CLEAR_ROOM = range(6)
_PEEK_SECONDS = 1.5


class JaxSkillParams(NamedTuple):
    """The numbers of `SkillParams`, as scalars."""

    speed: Any
    reaction: Any
    room_pause: Any
    peek_period: Any
    angle_crouch_range: Any


def jax_skill_params(params: SkillParams) -> JaxSkillParams:
    """The pytree form of skill params, cut to their bounds."""
    p = params.clamped()
    return JaxSkillParams(
        speed=jnp.float32(min(p.speed, RUN_SPEED)),
        reaction=jnp.float32(max(p.reaction, MIN_REACTION)),
        room_pause=jnp.float32(p.room_pause),
        peek_period=jnp.float32(max(p.peek_period, BOUNDS["peek_period"][0])),
        angle_crouch_range=jnp.float32(p.angle_crouch_range),
    )


class Goals(NamedTuple):
    """The goal of each of P bots. `waypoints` (P x W, -1 padded, `count` long) is the route of a
    `FOLLOW_ROUTE` and the areas of a `CLEAR_ROOM`; `area` is the area of the other goals; `point` is what a
    `HOLD_ANGLE` watches; `depart_at` is when a route starts. `centers` (P x W x 3) are the points of the
    areas of a `CLEAR_ROOM`."""

    kind: Any
    area: Any
    point: Any
    waypoints: Any
    count: Any
    depart_at: Any
    centers: Any


def no_goals(players: int, width: int) -> Goals:
    return Goals(
        kind=jnp.zeros(players, jnp.int32),
        area=jnp.full(players, -1, jnp.int32),
        point=jnp.zeros((players, 3), jnp.float32),
        waypoints=jnp.full((players, width), -1, jnp.int32),
        count=jnp.zeros(players, jnp.int32),
        depart_at=jnp.zeros(players, jnp.float32),
        centers=jnp.zeros((players, width, 3), jnp.float32),
    )


class SkillState(NamedTuple):
    """What the skills keep between calls: per bot (P) and per agent (A) knowledge of sightings."""

    goal: Goals
    pointer: Any
    pause_until: Any
    next_peek: Any
    first_seen: Any  # NaN when no enemy is known
    next_decision: Any
    last: IntentArrays
    known_first: Any  # A: when the sighting of the agent began, a team-wide memory
    known_last: Any
    known_position: Any  # A x 3
    known: Any  # A: the team has seen the agent


def idle_skill_intents(players: int) -> IntentArrays:
    """The intents of skills that ask for nothing: the motor's idle intents with no next area (`move_next` -1). It
    has every leaf the skills' intents have, so a state that holds them can start from it."""
    return idle_intents(players)._replace(move_next=jnp.full(players, -1, jnp.int32))


def skill_state(players: int, agents: int, width: int) -> SkillState:
    """The skills' state before their first call."""
    return SkillState(
        goal=no_goals(players, width),
        pointer=jnp.zeros(players, jnp.int32),
        pause_until=jnp.full(players, -jnp.inf, jnp.float32),
        next_peek=jnp.full(players, -jnp.inf, jnp.float32),
        first_seen=jnp.full(players, jnp.nan, jnp.float32),
        next_decision=jnp.full(players, -jnp.inf, jnp.float32),
        last=idle_skill_intents(players),
        known_first=jnp.zeros(agents, jnp.float32),
        known_last=jnp.zeros(agents, jnp.float32),
        known_position=jnp.zeros((agents, 3), jnp.float32),
        known=jnp.zeros(agents, jnp.bool_),
    )


def _same_goal(a: Goals, b: Goals) -> jax.Array:
    same = jnp.ones(a.kind.shape, jnp.bool_)
    for x, y in zip(a, b, strict=True):
        eq = x == y
        same = same & (eq if eq.ndim == 1 else eq.reshape(eq.shape[0], -1).all(axis=1))
    return same


def _pick(mask: jax.Array, a: IntentArrays, b: IntentArrays) -> IntentArrays:
    """`a` where `mask` (P) holds, else `b`."""
    picked: IntentArrays = jax.tree.map(lambda x, y: jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)
    return picked


def _intent(base: IntentArrays, **fields: Any) -> IntentArrays:
    return base._replace(**fields)


def skills(  # noqa: PLR0915
    obs: TeamObservations, goals: Goals, state: SkillState, params: JaxSkillParams, key: jax.Array
) -> tuple[IntentArrays, SkillState]:
    """One decision step of the level-1 skills of a team: the intents of its P bots and the new state."""
    now = jax.lax.optimization_barrier(obs.time)
    players = obs.alive.shape[0]
    live = obs.alive & obs.active
    # A bot that died is forgotten and starts afresh when it respawns.
    gone = new_lives(obs)
    fresh = skill_state(players, state.known.shape[0], goals.waypoints.shape[1])

    def reset(old: Any, new: Any) -> Any:
        return jnp.where(gone.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)

    st = state._replace(
        goal=jax.tree_util.tree_map(reset, state.goal, fresh.goal),
        pointer=reset(state.pointer, fresh.pointer),
        pause_until=reset(state.pause_until, fresh.pause_until),
        next_peek=reset(state.next_peek, fresh.next_peek),
        first_seen=reset(state.first_seen, fresh.first_seen),
        next_decision=reset(state.next_decision, fresh.next_decision),
        last=jax.tree_util.tree_map(reset, state.last, fresh.last),
    )
    # Share what each bot sees: a sighting starts a memory that fades after SIGHT_MEMORY seconds.
    seen_by_any = (obs.enemies & live[:, None]).any(axis=0)
    renew = seen_by_any & (~st.known | (now - st.known_last > SIGHT_MEMORY))
    known_first = jnp.where(renew, now, st.known_first)
    known_last = jnp.where(seen_by_any, now, st.known_last)
    known_position = jnp.where(seen_by_any[:, None], obs.positions, st.known_position)
    known = st.known | seen_by_any
    # The goal changed: start it from its first step.
    changed = ~_same_goal(goals, st.goal)
    pointer = jnp.where(changed, 0, st.pointer)
    pause_until = jnp.where(changed, -jnp.inf, st.pause_until)
    # The targets each bot knows: what it sees, and what a teammate saw long enough ago and not too long ago.
    shared = known & (now - known_first >= SHARE_DELAY - SLACK) & (now - known_last <= SIGHT_MEMORY)
    candidates = obs.enemies | shared[None, :]
    own = obs.positions[obs.players]
    distance = jnp.sqrt(((known_position[None, :, :] - own[:, None, :]) ** 2).sum(axis=2))
    # An enemy in sight comes before a nearer one that is only remembered: that one may be behind a wall, or dead.
    first = jnp.where(obs.enemies.any(axis=1)[:, None], obs.enemies, candidates)
    nearest = jnp.argmin(jnp.where(first, distance, jnp.inf), axis=1).astype(jnp.int32)
    has_target = candidates.any(axis=1)
    near_distance = jnp.take_along_axis(distance, nearest[:, None], axis=1)[:, 0]
    sees_nearest = jnp.take_along_axis(obs.enemies, nearest[:, None], axis=1)[:, 0]
    nearest_point = known_position[nearest]
    # Engaging: fire after the reaction time at the nearest enemy in sight; with none, look at where one was.
    engage_first = jnp.where(has_target, jnp.where(jnp.isnan(st.first_seen), now, st.first_seen), jnp.nan)
    ready = has_target & sees_nearest & (now - engage_first >= jnp.maximum(params.reaction, MIN_REACTION) - SLACK)
    near_crouch = has_target & (near_distance <= params.angle_crouch_range)
    # Only the route skill names a next area: every other intent has none.
    base = idle_skill_intents(players)
    here = obs.nav_area
    speed = jnp.full(players, jnp.clip(params.speed, 0.0, RUN_SPEED), jnp.float32)

    def engaged(crouch: Any) -> IntentArrays:
        return _intent(
            base,
            move_to=here,
            crouch=crouch,
            aim_at=jnp.where(sees_nearest, nearest, -1),
            has_aim_point=~sees_nearest,
            aim_point=jnp.where(sees_nearest[:, None], 0.0, nearest_point),
            fire=ready,
        )

    engage = engaged(jnp.zeros(players, jnp.bool_))

    def on_the_way(to: Any) -> IntentArrays:
        # A bot that walks shoots at the enemy it sees and keeps walking.
        return _intent(base, move_to=to, speed=speed, aim_at=engage.aim_at, fire=engage.fire & (engage.aim_at >= 0))

    kind = goals.kind
    width = goals.waypoints.shape[1]
    # Follow a route: wait for the departure, then walk the waypoints, engaging on the way.
    waiting = (goals.count == 0) | (now < goals.depart_at - SLACK)

    def advance(_: int, p: jax.Array) -> jax.Array:
        current = jnp.take_along_axis(goals.waypoints, jnp.minimum(p, width - 1)[:, None], axis=1)[:, 0]
        moved: jax.Array = p + (~waiting & (p < goals.count - 1) & (here == current))
        return moved

    route_pointer = jax.lax.fori_loop(0, width, advance, pointer)
    route_to = jnp.take_along_axis(goals.waypoints, jnp.minimum(route_pointer, width - 1)[:, None], axis=1)[:, 0]
    # The waypoint after `route_to`, for a level 0 that reads where its route goes next; -1 on the last one.
    after_pointer = route_pointer + 1
    after_to = jnp.take_along_axis(goals.waypoints, jnp.minimum(after_pointer, width - 1)[:, None], axis=1)[:, 0]
    route_next = jnp.where(after_pointer < goals.count, after_to, -1).astype(jnp.int32)
    route = _pick(
        waiting,
        _intent(base, move_to=here),
        on_the_way(route_to)._replace(move_next=route_next),
    )
    # Clear a room: engage, else stop at each area to pie the corner toward the next one.
    last_area = jnp.maximum(goals.count - 1, 0)
    index = jnp.minimum(pointer, last_area)
    room_here = jnp.take_along_axis(goals.waypoints, index[:, None], axis=1)[:, 0]
    at_stop = (here == room_here) & (pointer < goals.count - 1)
    started = jnp.where(pause_until == -jnp.inf, now + params.room_pause, pause_until)
    done = at_stop & (now >= started - SLACK)
    pausing = at_stop & ~done
    next_center = jnp.take_along_axis(goals.centers, jnp.minimum(pointer + 1, width - 1)[:, None, None], axis=1)[
        :, 0, :
    ]
    advanced = jnp.where(done, pointer + 1, pointer)
    after = jnp.take_along_axis(
        goals.waypoints,
        jnp.minimum(advanced + (here == room_here), last_area)[:, None],
        axis=1,
    )[:, 0]
    clear = _pick(
        has_target,
        engage,
        _pick(
            goals.count == 0,
            base,
            _pick(
                pausing,
                _intent(
                    base,
                    move_to=room_here,
                    speed=speed,
                    primitive=jnp.full(players, PIE_CORNER, jnp.int32),
                    primitive_point=next_center,
                ),
                _intent(base, move_to=after, speed=speed),
            ),
        ),
    )
    clear_pointer = jnp.where(has_target | (goals.count == 0), pointer, advanced)
    clear_pause = jnp.where(
        has_target | (goals.count == 0),
        pause_until,
        jnp.where(at_stop, jnp.where(done, -jnp.inf, started), pause_until),
    )
    # Hold an angle: engage (crouching when the enemy is near), else peek every peek period.
    on_post = here == goals.area
    next_peek = jnp.where(on_post & ~has_target & (st.next_peek == -jnp.inf), now + params.peek_period, st.next_peek)
    peeking_now = on_post & ~has_target & (now >= next_peek - SLACK)
    next_peek = jnp.where(peeking_now, now + params.peek_period, next_peek)
    hold_pause = jnp.where(peeking_now, now + _PEEK_SECONDS, pause_until)
    peeking = now < hold_pause - SLACK
    held = _pick(
        has_target,
        engaged(near_crouch),
        _pick(
            ~on_post,
            _intent(base, move_to=goals.area, speed=speed),
            _pick(
                peeking,
                _intent(
                    base,
                    move_to=goals.area,
                    speed=speed,
                    primitive=jnp.full(players, PEEK, jnp.int32),
                    primitive_point=goals.point,
                ),
                _intent(
                    base,
                    move_to=goals.area,
                    crouch=jnp.ones(players, jnp.bool_),
                    has_aim_point=jnp.ones(players, jnp.bool_),
                    aim_point=goals.point,
                ),
            ),
        ),
    )
    hold_peek = jnp.where(has_target | ~on_post, st.next_peek, next_peek)
    hold_pause = jnp.where(has_target | ~on_post, pause_until, hold_pause)
    # The other goals.
    decided = _pick(
        (kind == MOVE_TO) | (kind == FALL_BACK),
        on_the_way(goals.area),
        _pick(
            kind == FOLLOW_ROUTE,
            route,
            _pick(
                kind == HOLD_ANGLE,
                held,
                _pick(kind == CLEAR_ROOM, clear, _pick(has_target, engage, base)),
            ),
        ),
    )
    # What each goal changes of the bot's own state.
    engages = (kind != FOLLOW_ROUTE) | ~waiting
    decided_first = jnp.where(engages, engage_first, st.first_seen)
    decided_pointer = jnp.where(
        kind == FOLLOW_ROUTE, route_pointer, jnp.where(kind == CLEAR_ROOM, clear_pointer, pointer)
    )
    decided_pause = jnp.where(kind == CLEAR_ROOM, clear_pause, jnp.where(kind == HOLD_ANGLE, hold_pause, pause_until))
    decided_peek = jnp.where(kind == HOLD_ANGLE, hold_peek, st.next_peek)
    # A decision is due now; between decisions the last intent stays.
    due = now >= st.next_decision - DECISION_STEP / 2
    # The barriers here keep the compiler from merging a product into the sum after it: the last digit of a decision's
    # time would then depend on the program around it.
    lateness = jax.lax.optimization_barrier(jax.random.normal(key, (players,)) * DECISION_NOISE)
    new_decision = jnp.where(due, now + DECISION_STEP + lateness, st.next_decision)
    out = _pick(due, decided, st.last)
    reload = scripted_reload(obs)
    if reload is not None:
        out = out._replace(reload=reload)
    new = SkillState(
        goal=goals,
        pointer=jnp.where(due, decided_pointer, pointer),
        pause_until=jnp.where(due, decided_pause, pause_until),
        next_peek=jnp.where(due, decided_peek, st.next_peek),
        first_seen=jnp.where(due, decided_first, st.first_seen),
        next_decision=new_decision,
        last=out,
        known_first=known_first,
        known_last=known_last,
        known_position=known_position,
        known=known,
    )
    return out, new


__all__ = [
    "CLEAR_ROOM",
    "FALL_BACK",
    "FOLLOW_ROUTE",
    "HOLD_ANGLE",
    "MOVE_TO",
    "NO_GOAL",
    "Goals",
    "JaxSkillParams",
    "SkillState",
    "idle_skill_intents",
    "jax_skill_params",
    "no_goals",
    "skill_state",
    "skills",
]
