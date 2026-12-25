"""Episode reward, physics, flight, water, trigger and jitted batch step/reset logic for `mapgen.sim.level0env`."""

from __future__ import annotations

import functools
from typing import (
    Any,
    Final,
    NamedTuple,
)

import jax
import jax.numpy as jnp

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import (
    breakage,
    bullet_damage,
    drowning,
    gunaim,
    hullfield,
    hurt,
    jaxdrops,
    jumping,
    level0guns,
    level0order,
    level0recoil,
    level0weapons,
    settings,
    speedfactors,
    viewpunch,
    weightmotion,
)
from mapgen.sim._level0env_fields import (
    _after_flight,
    _after_hits,
    _after_slides,
    _at_doors,
    _bad_gun_seconds,
    _beside_view,
    _body_stances,
    _dead,
    _eyes_of,
    _falls,
    _ground_batch,
    _in_order,
    _kick_key,
    _landed,
    _met,
    _Motion,
    _motor_phase,
    _needless_reload,
    _over,
    _target_fires,
    _TargetRounds,
    waypoint_reached,
)
from mapgen.sim._level0env_observe import (
    _exposure,
    _gun_table,
    _health,
    _in_sight,
    _melee_of,
    _observe,
    _past_boards,
    _recoil_table_of,
    _remember,
    _reset_one,
    _route_ordered,
    _route_point,
    _wrap,
    area_of,
    climb_ladders,
    episode_centers,
    eye_height,
    goal_distance,
    is_prone,
    leaned_points,
    on_the_ladder,
    ordered_pace,
    ordered_switch,
    resolved_order,
    route_ahead,
    route_index,
    seen_from,
    sight_clear,
)
from mapgen.sim._level0env_types import (
    _NOTHING_WHEN_OVER,
    EPISODE_AXES,
    FOLLOW_MID_ROUTE,
    FOLLOW_NONE,
    LEARNER,
    NEEDLESS_RELOAD_WEIGHT,
    REACH_RADIUS,
    REACHED,
    REACHED_WALKING,
    SERVER_STREAM,
    SHARED_FIELDS,
    TARGET,
    Level0Config,
    Level0State,
    Observation,
    StepInfo,
    StepResult,
    within_reach,
)
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import (
    PEEK,
    PIE_CORNER,
    SLACK,
    IntentArrays,
    MotorState,
    clamp_view,
    hit_box_offset,
    limit_speed,
    look_at,
    stamina_spent,
)
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.motorconstants import PEEK_OFFSET


def _step_one(  # noqa: PLR0917 - the pieces of one step
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    seen: jax.Array,
    targets: jax.Array,
    fall_health: jax.Array,
    landed: jax.Array,
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    """One step of an episode, whose bots the motor moved as `motion` and the mover put at `positions` (learner,
    target), where the learner sees the target when `seen`, and a fall took `fall_health` from it and ended at the speed
    `landed` (0: it did not land). An episode that ends at its goal (a goal reward and `Level0Config.end_at_goal`) ends
    the step the bot first reaches the goal: it is `done` from then on, the bot stays where it stopped and nothing more
    is paid."""
    over = _over(state)
    new, obs, reward, done, info = _play_step(state, motion, positions, seen, targets, fall_health, landed)
    held = state._replace(step=new.step, time=new.time)
    kept = {
        name: jax.tree.map(
            lambda frozen, moved: jnp.where(over, frozen, moved), getattr(held, name), getattr(new, name)
        )
        for name in Level0State._fields
        if name not in SHARED_FIELDS
    }
    new = new._replace(**kept)
    obs = jax.tree.map(lambda frozen, moved: jnp.where(over, frozen, moved), _observe(new, False), obs)
    ended = new.reached & new.ends_at_goal
    # An episode that is over records no more hits, damage or sightings: the policy still acts on its frozen state.
    nothing = {
        name: jnp.where(over, jnp.zeros_like(value), value)
        for name in _NOTHING_WHEN_OVER
        if (value := getattr(info, name)) is not None
    }
    info = info._replace(**nothing, reached=new.reached, goal_done=ended, running=~over, carried_out=new.carried_out)
    if info.killed is not None:
        # The frozen health says if the target died.
        info = info._replace(killed=new.target_health <= 0.0)
    return new, obs, jnp.where(over, 0.0, reward), done | ended, info


def ideal_seconds(state: Level0State) -> Any:
    """The seconds a bot needs to come within `REACH_RADIUS` of the goal at the speed of its order's stance and
    gait (the path to the goal less the radius, over the pace, at least one step); None without an order. Arrival
    counts at the radius, so a bot that goes exactly as ordered takes this long. The path is the current order's
    leg (`Level0State.leg_distance`): with a follow-up, each order is graded from where it was given."""
    if state.order is None:
        return None
    distance = goal_distance(state)
    if state.leg_distance is not None:
        # NaN: an episode with one order, whose leg is the whole route to the goal.
        distance = jnp.where(jnp.isnan(state.leg_distance), distance, state.leg_distance)
    return jnp.maximum(distance - REACH_RADIUS, ordered_pace(state) * state.dt) / ordered_pace(state)


class _FollowUp(NamedTuple):
    """One step's follow-up order (`_follow_up`): whether one is still to come before this step's arrival counts
    (`pending`), and the goal, follow-up, leg start and leg length the episode has after the step."""

    pending: Any
    goal: Any
    follow_up: Any
    leg_start: Any
    leg_distance: Any


def _follow_up(state: Level0State, near: Any, time: Any, position: Any, route_at: Any) -> _FollowUp:
    """The follow-up order of one episode this step. An on-arrival follow-up is given when the bot reaches its first
    goal or goes past it (`route_at`, the route place of the bot's area, lies at or beyond the first goal along the
    route), a mid-route one at its drawn time or on that arrival, whichever comes first. Giving it moves the goal to
    the follow-up goal and starts a new leg: its time counts from now, over the route left from the bot to the goal
    (from the first goal on arrival, else from the route point nearest the bot)."""
    if state.follow_up is None:
        return _FollowUp(jnp.bool_(False), state.goal, None, None, None)
    pending = state.follow_up != FOLLOW_NONE
    # A bot that cuts a bend or drops past its first goal never comes within reach of it; without this the
    # follow-up never comes and the last goal can never be reached. Until it is given, `leg_distance` is the
    # first goal's distance along the route.
    arrived = near if route_at is None else near | (state.route_arc[route_at] >= state.leg_distance)
    give = pending & (arrived | ((state.follow_up == FOLLOW_MID_ROUTE) & (time >= state.follow_time)))
    total = jnp.minimum(goal_distance(state), state.route_arc[-1])
    nearest = state.route_arc[jnp.argmin(jnp.linalg.norm(state.route - position, axis=-1))]
    covered = jnp.where(arrived, state.leg_distance, jnp.minimum(nearest, state.leg_distance))
    return _FollowUp(
        pending,
        jnp.where(give, state.follow_goal, state.goal),
        jnp.where(give, FOLLOW_NONE, state.follow_up),
        jnp.where(give, time, state.leg_start),
        jnp.where(give, jnp.maximum(total - covered, 0.0), state.leg_distance),
    )


# The seconds a turn onto an ordered point may take: the exam's limit, and what the `time` term grades a turn against.
# A half turn at the standing turn limit takes less than a second. A first value.
TURN_SECONDS: Final = 1.5


def view_on_point(motor: MotorState, point: Any) -> Any:
    """Whether the view of a bot is within the angle that a hit box at `point` covers (`jaxmotor.hit_box_offset`), the
    angle that would hit a target there."""
    yaw, pitch = look_at(motor.position, point)
    distance = jnp.linalg.norm(point - motor.position)
    return hit_box_offset(_wrap(yaw - motor.yaw), pitch - motor.pitch, distance) <= 1.0


def _time_paid(state: Level0State) -> Any:
    """The `time` cost of a step before its weight's sign: with an order, the weight times the step as a share of
    `ideal_seconds` (of `TURN_SECONDS` for a turn order), so a bot that takes exactly the ideal time pays the weight
    once (a ratio of 1). Without one,
    the weight times the episode's urgency (when it has one) times the step's seconds, in that order."""
    ideal = ideal_seconds(state)
    if ideal is not None:
        ideal = jnp.where(state.turns, TURN_SECONDS, ideal)
        return state.weights[3] * state.dt / ideal
    if state.urgency is None:
        return state.weights[3] * state.dt
    return (state.weights[3] * state.urgency) * state.dt


def _path_paid(state: Level0State, path_error: Any) -> Any:
    """What the path term has charged the episode once this step is paid (a positive sum)."""
    return state.path_paid + state.weights[0] * state.dt * path_error


def _path_reward(state: Level0State, path_error: Any, reached_now: Any) -> Any:
    """The path term of a step. The charges of an episode that ends at its goal are paid back on the step it gets
    there, so path error never makes reaching the goal cost more than missing it."""
    paid = _path_paid(state, path_error)
    return state.path_paid - paid + jnp.where(reached_now & state.ends_at_goal, paid, 0.0)


def _shot_cost(state: Level0State, fired: Any) -> Any:
    """The rounds the `shot` term charges: all of them, but with an order only those fired while it says fire = no
    (under fire = yes accuracy is paid through `hit`)."""
    if state.order is None:
        return fired
    return jnp.where(state.order.fire, 0.0, fired)


def _picks_up(state: Level0State, learner: MotorState, use: Any, time: Any) -> Any:
    """Whether the bot picks up the ordered item this step: it presses `use` (`level0order.with_use`: only while the
    order after the conflict rows asks for a pickup), the item is not yet taken, the step ends within the
    search limit, and the game's use search from the bot's eye along its view finds the item (`jaxdrops._use_search`,
    the use search of `pickup_tick`) with no wall, glass or grate before it. Always False without `orders`."""
    if state.picked is None or use is None:
        return jnp.bool_(False)
    order = resolved_order(state)[0]
    item = jaxdrops.ItemTables(
        kind=jnp.full(1, jaxdrops.GRENADE, jnp.int32),
        pos=jnp.asarray(order.pickup_point, jnp.float32)[None],
        gun=jnp.zeros(1, jnp.int32),
        rounds=jnp.zeros(1, jnp.int32),
        count=jnp.ones(1, jnp.int32),
        grenade_kind=jnp.zeros(1, jnp.int32),
    )
    yaw, pitch = jnp.radians(learner.yaw), jnp.radians(learner.pitch)
    view = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
    eye = learner.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(learner)
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    clear = ~state.has_hull | jaxdrops.hand_reaches(grid, eye[None], item)[0]
    found = jaxdrops._use_search(item, eye, view, clear)[0][0]
    return use & ~state.picked & (time <= state.pickup_search + SLACK) & found


def _unfired(gun: dict[str, Any], rounds: Any, unlimited: Any) -> dict[str, Any]:
    """`gun` (its state after a step) with the last `rounds` rounds of the step still in it: its shooter died first. A
    gun that never runs dry (`unlimited`) is full anyway."""
    kept = jnp.where(unlimited, 0, rounds)
    return {
        **gun,
        "clip": gun["clip"] + kept.astype(gun["clip"].dtype),
        "estimate": gun["estimate"] + kept.astype(gun["estimate"].dtype),
        "shots": gun["shots"] - rounds.astype(gun["shots"].dtype),
    }


def with_empty_second_place(state: Level0State) -> Level0State:
    """`state`, whose bots carry one gun, with an empty place for a second one and no switch order, so that it stacks in
    one batch with a stage that orders switches (`mapgen.sim.rehearsal`)."""
    count = state.step.shape[0]
    own = state.drawn_gun_table
    both, gun = jax.vmap(level0weapons.with_second)(own, own, state.gun, jnp.zeros(count, jnp.bool_))

    def twice(field: Any) -> Any:
        return jax.tree.map(lambda a: jnp.stack([a, a], axis=1), field)

    return state._replace(
        gun=gun,
        drawn_gun_table=both,
        drawn_recoil_table=twice(state.drawn_recoil_table),
        guns_ammo=twice(state.loadout_ammo),
        guns_vectors=twice(state.loadout_weapon),
        switch_times=jnp.full((count, 2), jnp.inf, jnp.float32),
    )


def passive_target(state: Level0State, armed: Level0State) -> Level0State:
    """`state`, whose target never fires, with the target gun fields of `armed`, so that the two stack in one batch
    (`mapgen.sim.rehearsal`). The gun it gets reaches no distance, and a target with such a gun neither turns to the bot
    nor fires (`_target_round`)."""
    count = state.step.shape[0]

    def rows(field: Any) -> Any:
        return jax.tree.map(lambda a: jnp.broadcast_to(a[:1], (count, *a.shape[1:])), field)

    table = rows(armed.target_gun_table)
    return state._replace(
        target_gun=rows(armed.target_gun),
        target_recoil_table=rows(armed.target_recoil_table),
        target_gun_table=table._replace(cutoff=jnp.zeros_like(table.cutoff)),
        target_hit_model=armed.target_hit_model,
        target_sees=jnp.zeros(count, jnp.bool_),
        slowed=jnp.ones((count, 2), jnp.float32) if state.slowed is None else state.slowed,
    )


def _last_group(groups: Any) -> Any:
    """The hit group of the last of a step's rounds that hit (`groups`, R: under 0 for a round that did not); -1 for
    none."""
    at = jnp.where(groups >= 0, jnp.arange(len(groups)), -1)
    return jnp.where(jnp.max(at) >= 0, groups[jnp.argmax(at)], -1.0)


def _after_bullets(state: Level0State, hits: Any, landing: Any, struck: Any) -> Any:
    """The hit factors of the top speed (`Level0State.slowed`) after the step's rounds: the learner's rounds that
    `hits` (R) says hit the target, in the groups of `landing`, and the target's last round that hit the learner, in
    group `struck` (None: it has no gun). A melee hit slows nobody."""
    if state.slowed is None:
        return None
    none = jnp.float32(-1.0)
    given = none
    if landing is not None and _melee_of(state) is None:
        given = _last_group(jnp.where(hits, jnp.atleast_2d(landing)[:, 0], none))
    return speedfactors.after_hit(
        state.slowed, jnp.stack([none if struck is None else struck, given]), state.play_values
    )


def _bipod_of_gun(before: MotorState, learner: MotorState, end: Any) -> dict[str, Any]:
    """What `level0guns.tick` reads of the learner's bipod: whether it is down, whether it changed in this step, and how
    long after the step's end (`end`) it is at rest."""
    if learner.bipod_stance is None:
        return {}
    down = learner.bipod_stance >= 0
    left = 0.0 if learner.bipod_ready_at is None else jnp.maximum(learner.bipod_ready_at - end, 0.0)
    return {"bipod_down": down, "bipod_changed": down != (before.bipod_stance >= 0), "bipod_left": left}


def _on_ladder(state: Level0State, bot: int) -> Any:
    """Whether the move type of `bot` is the ladder's at the start of this step (None: no ladders)."""
    if state.climb_link is None:
        return None
    ends = state.ladder_ends[state.map_id].reshape(-1, 2, 3)
    return on_the_ladder(ends, state.climb_link[bot], state.climb_time[bot], state.dt)


def _target_round(state: Level0State, target: MotorState, key: jax.Array, exposed: Any, distance: Any) -> Any:
    """The target's gun after this step and the rounds it fires (None without `target_fires`). A round that lands takes
    its damage."""
    if state.target_gun is None:
        return None
    gun, shots = level0guns.tick(
        state.target_gun_table,
        state.target_gun,
        unlimited=jnp.bool_(True),
        firing=_target_fires(state),
        reload=jnp.bool_(False),
        key=jax.random.fold_in(key, 11),
        on_ladder=_on_ladder(state, TARGET),
    )
    reach = state.target_gun_table.cutoff[gun["kit"][0]]
    on_target, lost = _landed(target, shots)
    takes = jnp.where(exposed & (distance <= reach), lost, 0.0)
    group = jnp.atleast_2d(target.landing)[:, 0]
    # The game scales the damage of a bot after it has punched the view.
    hit = jnp.where(on_target & exposed & (distance <= reach), group, -1.0)
    return _TargetRounds(gun, shots, takes * state.bot_scale, viewpunch.hit_pitch(group, takes), hit)


# The slack on the time in sight of a peek: one level-0 step on the way out and one on the way back.
WATCH_SLACK: Final = 0.1


def peek_seconds(speed: Any, crouch: Any) -> Any:
    """The seconds a peek takes from cover to the end of its sidestep (`PEEK_OFFSET` units) at an ordered speed and
    stance: a primitive goes at the run speed at most."""
    return PEEK_OFFSET / jnp.maximum(jnp.minimum(limit_speed(speed, crouch), RUN_SPEED), 1.0)


def _carries_out(state: Level0State, clear: Any) -> tuple[Any, Any]:
    """The seconds the watch point has now been in sight without a break, and whether the bot carries out its order in
    this step. `clear` is whether an eye at the watch point and the bot's eye see each other. The watch point is the
    target's place: the target of a peek or a pie corner stands there and never moves.

    - A peek is carried out in the step the bot is back in cover, when it had the watch point in sight for the whole
      ordered hold, and for no longer than the hold and the way out and back take.
    - A pie corner ends at the opening and has no way back: it is carried out once the watch point has been in sight for
      the ordered hold.

    It grades what came of the order, not the keys: a bot that walks out and back in time carries out a peek too."""
    order = state.order
    watched = jnp.where(clear, state.watched + state.dt, 0.0)
    held = order.primitive_hold - state.dt / 2.0
    longest = order.primitive_hold + 2.0 * (peek_seconds(order.speed, order.crouch) + WATCH_SLACK)
    peek = (order.primitive == PEEK) & ~clear & (state.watched >= held) & (state.watched <= longest)
    pie = (order.primitive == PIE_CORNER) & (watched >= held)
    return watched, peek | pie


def _play_step(  # noqa: PLR0915, PLR0917 - the pieces of one step
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    seen: jax.Array,
    targets: jax.Array,
    fall_health: jax.Array,
    landed: jax.Array,
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    key, history, applied, lag, before, learner, target, _, style, walk, _ = motion
    now = state.time
    # Nothing walks through a wall: the hull moves against the mesh, or onto the nav ground without one.
    learner_wanted, target_wanted = learner.position, target.position
    learner = learner._replace(position=positions[0])
    target = target._replace(position=positions[1])
    learner, target = _met(state, motion, learner, target)
    velocity = (learner.position - before.position) / state.dt
    view_rate = jnp.stack([_wrap(learner.yaw - before.yaw), learner.pitch - before.pitch]) / state.dt
    last = state.route.shape[0] - 1
    reach = REACHED if walk is None else REACHED_WALKING
    reached = waypoint_reached(state, learner.position, learner_wanted, state.route[state.progress], reach)
    progress = jnp.where(reached, jnp.minimum(state.progress + 1, last), state.progress)
    target_reached = waypoint_reached(state, target.position, target_wanted, state.target_route[state.target_next])
    target_next = jnp.where(target_reached, jnp.minimum(state.target_next + 1, last), state.target_next)
    time = now + state.dt
    path_error = jnp.linalg.norm(
        learner.position - _route_point(state.route, state.route_arc, ordered_pace(state) * time)
    )
    # A leaning learner shoots from its leaned shot start and shows its leaned head.
    shot, head = leaned_points(learner)
    area = area_of(state, shot)
    visible = state.visible[state.map_id, area, area_of(state, target.position)]
    gun, aimed = state.gun, learner
    # A lowered weapon fires no round: the gun reads the same ready time as the motor (None without the switch).
    ready_at = learner.weapon_ready_at
    shots: Any = None
    wasted: Any = None
    charged: Any = None
    if gun is not None:
        before_clip, before_kind = gun["clip"][0], gun["kind"][0]
        reload = applied.reload if state.order is None else applied.reload | resolved_order(state)[0].reload
        switching = ordered_switch(state)
        if switching is not None:
            # A reload asked for with the switch was for the gun that goes away.
            reload = reload & ~switching
        kick_key = _kick_key(key)
        key, k_gun = jax.random.split(key)
        burst, semi = level0order.fire_flags(applied.fire_mode)
        gun, shots = level0guns.tick(
            _gun_table(state),
            gun,
            unlimited=state.gun_unlimited,
            firing=applied.fire if ready_at is None else applied.fire & (ready_at <= now + state.dt + SLACK),
            # The reload is the order's (a scripted test policy may still ask with its intent).
            reload=reload,
            key=k_gun,
            switch=applied.switch,
            burst=burst,
            semi=semi,
            next_gun=switching,
            aim_held=False if applied.sights is None else applied.sights,
            count_error=state.habits["ammo_error"],
            on_ladder=_on_ladder(state, LEARNER),
            **_bipod_of_gun(before, learner, now + state.dt),
        )
        recoil, kick = level0recoil.after_shots(
            _recoil_table_of(state._replace(gun=gun)),
            state.recoil,
            shots,
            kick_key,
            state.dt,
            crouched=applied.crouch,
            prone=is_prone(learner),
            # The engine reads the length of the 3D velocity the player has when the round leaves.
            speed=jnp.linalg.norm(velocity, axis=-1),
            lean=0.0 if learner.lean is None else learner.lean,
            deployed=None if learner.bipod_stance is None else learner.bipod_stance >= 0,
            aimed=learner.sights,
            spent=stamina_spent(learner),
            holds=None if learner.gun is None else learner.gun.held,
            # The gun counts this step's time from its start.
            first=jnp.maximum(gun["shot_at"][0], 0.0),
        )
        kicked_yaw, kicked_pitch = clamp_view(learner.yaw + kick[0], learner.pitch + kick[1])
        learner = learner._replace(yaw=kicked_yaw, pitch=kicked_pitch)
        if learner.gun is not None:
            in_hand = _recoil_table_of(state._replace(gun=gun)).aim
            learner = learner._replace(gun=gunaim.kicked(in_hand, learner.gun, kick, **_beside_view(learner)))
        if switching is not None:
            # The step of a switch counts the rounds of the gun in hand after it.
            before_clip = jnp.where(switching, gun["clip"][0], before_clip)
        wasted = _bad_gun_seconds(state, gun, reload, before_clip, before_kind)
        # The reward charges a needless reload's seconds `NEEDLESS_RELOAD_WEIGHT` times over; they are in `wasted` once.
        charged = wasted + (NEEDLESS_RELOAD_WEIGHT - 1.0) * jnp.where(
            _needless_reload(state, gun, before_clip), state.dt, 0.0
        )
    # The target's eye must have a clear line to the learner's eye, whatever the stance switches, so a bot behind cover
    # in a seen area is not hit. On a map without a sight field the area table decides.
    up = jnp.array([0.0, 0.0, 1.0])
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    # `targets` is the batch-wide flag (not mapped by the episode map), so the branch stays a real branch and a
    # step with no target in any episode traces no eye line.
    target_clear = jax.lax.cond(
        targets,
        lambda: sight_clear(grid, target.position + up * EYE_HEIGHT, head + up * eye_height(learner)),
        lambda: jnp.zeros((), jnp.bool_),
    )
    target_clear |= _past_boards(
        state, target.position + up * EYE_HEIGHT, head + up * eye_height(learner), state.has_target
    )
    in_sight = state.has_target & jnp.where(state.has_hull, target_clear, visible)
    # Where the map has a field, that field decides what is in the way of a round (`_through`).
    reachable = state.has_target & (visible | state.has_hull)
    # Every round that the gun fired in the step lands on its own.
    on_target, lost = _landed(learner, 1 if shots is None else shots)
    hits = on_target & reachable
    if gun is not None:
        # A bullet past the gun's `maxrange` does nothing, also where no hit model lands the round.
        hits = hits & (jnp.linalg.norm(target.position - shot) <= _gun_table(state).cutoff[gun["kit"][0]])
    counted = now >= learner.reaction_time
    # The learner's waypoint moves on only near an area centre (`waypoint_reached`), which its move points miss.
    route_at = None
    if state.route_at is not None:
        route_at = route_index(episode_centers(state), state.area_count, state.route, state.route_at, learner.position)
    # Arrival is outcome only: the bot is within reach of the goal, by whatever path it took.
    near = within_reach(learner.position, state.goal)
    follow = _follow_up(state, near, time, learner.position, route_at)
    # Reaching a goal with a follow-up still to come issues the follow-up and nothing else.
    near = near & ~follow.pending
    if state.turns is not None:
        near = jnp.where(state.turns, view_on_point(learner, state.order.aim_point), near)
    reached_now = near & ~state.reached
    by_area = seen_from(state, area_of(state, target.position), head)
    clear = jnp.where(state.has_hull, target_clear, by_area)
    exposed = state.has_target & clear
    enemy = _target_round(state, target, key, exposed, jnp.linalg.norm(learner.position - target.position))
    taken: Any = None
    struck, struck_group = jnp.float32(jnp.nan), None
    if enemy is not None and gun is not None:
        # The learner and the target fire in the order of their rounds, and the dead fire no more.
        mine, theirs = _in_order(state, jnp.where(hits, lost, 0.0), shots, gun, enemy)
        hits, on_target = hits & mine, on_target & mine
        gun = _unfired(gun, shots - jnp.sum(mine), state.gun_unlimited)
        shots = jnp.sum(mine).astype(shots.dtype)
        left = jnp.maximum(hullfield.FALL_FULL_HEALTH - state.fall_lost[LEARNER], 0.0)
        taken = jnp.minimum(jnp.sum(jnp.where(theirs, enemy.takes, 0.0)), left)
        struck = viewpunch.strongest(*jnp.where(theirs, enemy.punches, jnp.nan))
        struck_group = _last_group(jnp.where(theirs, enemy.groups, -1.0))
    hit = jnp.any(hits)
    learner = learner._replace(fired=jnp.any(on_target))
    target_health, has_target, removed = _after_hits(state, hit, jnp.sum(jnp.where(hits, lost, 0.0)))
    # The hit term pays the hit count; with target health it pays the health removed, as a share of a full health.
    paid = hit.astype(jnp.float32) if target_health is None else removed / bullet_damage.FULL_HEALTH
    rounds = (applied.fire if shots is None else shots).astype(jnp.float32)
    against, disobeyed = jnp.bool_(False), None
    watched = carried_out = None
    if state.order is not None:
        # A hit against an order not to fire is no outcome of the order. The first round fired against it is.
        allowed = jnp.asarray(resolved_order(state)[0].fire)
        paid = jnp.where(allowed, paid, 0.0)
        against = ~allowed & (rounds > 0)
        disobeyed = state.disobeyed | against
        against = against & ~state.disobeyed
        watched, does_now = _carries_out(state, clear)
        carried_out = state.carried_out | does_now
    reached_turn = jnp.bool_(False) if state.turns is None else state.turns
    reward = (
        _path_reward(state, path_error, reached_now)
        + state.weights[1] * paid
        + jnp.where(reached_turn, state.weights[11], state.weights[2]) * reached_now.astype(jnp.float32)
        - _time_paid(state) * (~state.reached).astype(jnp.float32)
        - state.weights[4] * fall_health / hullfield.FALL_FULL_HEALTH
        - state.weights[5] * state.dt * exposed.astype(jnp.float32)
        - state.weights[6]
        * _shot_cost(state, (applied.fire if shots is None else shots).astype(jnp.float32))
        * (~hit).astype(jnp.float32)
        - state.weights[8] * (applied.fire if shots is None else shots).astype(jnp.float32) * (~hit).astype(jnp.float32)
        + state.weights[9] * _picks_up(state, learner, applied.use, time).astype(jnp.float32)
    )
    if state.order is not None:
        reward = reward - state.weights[12] * against.astype(jnp.float32)
        reward = reward + state.weights[13] * (carried_out & ~state.carried_out).astype(jnp.float32)
    if taken is not None:
        reward = reward - state.weights[10] * taken / hullfield.FALL_FULL_HEALTH
    if shots is not None:
        reward = reward - state.weights[7] * jnp.where(seen, charged, 0.0).astype(jnp.float32)
    new = state._replace(
        key=key,
        step=state.step + 1,
        time=time,
        # The landing is read this step only; the stored motors keep the shape they had at reset.
        motors=jax.tree.map(
            lambda a, b: jnp.stack([a, b]),
            learner._replace(landing=None),
            target._replace(landing=None, fired=jnp.any(target.fired)),
        ),
        progress=progress,
        order=_route_ordered(
            state._replace(goal=follow.goal, follow_up=follow.follow_up, leg_distance=follow.leg_distance),
            progress,
            route_at,
            learner.position,
        ),
        order_before=None if state.order_late is None else state.order,
        route_at=route_at,
        target_next=target_next,
        history=history,
        lag=lag,
        reached=state.reached | near,
        path_paid=_path_paid(state, path_error),
        goal=follow.goal,
        follow_up=follow.follow_up,
        leg_start=follow.leg_start,
        leg_distance=follow.leg_distance,
        velocity=velocity,
        walk=None
        if walk is None
        else weightmotion.held_back(walk, before.position, learner_wanted, learner.position, state.dt),
        view_rate=view_rate.astype(jnp.float32),
        gun=gun,
        recoil=recoil if gun is not None else None,
        loadout_ammo=state.loadout_ammo if state.guns_ammo is None else state.guns_ammo[gun["kit"][0]],
        loadout_weapon=state.loadout_weapon if state.guns_ammo is None else state.guns_vectors[gun["kit"][0]],
        target_health=target_health,
        has_target=has_target,
        target_gun=None if enemy is None else enemy.gun,
        slowed=_after_bullets(state, hits, learner.landing, struck_group),
        # A gun that reaches no distance is a passive target's (`passive_target`).
        target_sees=None
        if taken is None or enemy is None
        else exposed & (state.target_gun_table.cutoff[enemy.gun["kit"][0]] > 0.0),
        picked=None if state.picked is None else state.picked | _picks_up(state, learner, applied.use, time),
        disobeyed=disobeyed,
        breaking_taken=_after_shots(state, aimed, target, applied.fire if shots is None else shots, enemy),
        view_punch=None
        if state.view_punch is None
        else viewpunch.step(
            state.view_punch,
            state.dt,
            landed=landed,
            side=jax.random.uniform(jax.random.fold_in(key, 13), minval=-1.0, maxval=1.0),
            struck=struck,
            values=state.play_values,
            **_jump_punch(motion),
        ),
        watched=watched,
        carried_out=carried_out,
    )
    new = _remember(new, seen)
    return (
        new,
        _observe(new, False),
        reward,
        new.step >= new.steps,
        StepInfo(
            path_error,
            hit,
            counted,
            new.reached,
            fall_health > 0.0,
            exposed,
            state.map_id,
            style,
            seen,
            jnp.bool_(False),
            shots,
            None if shots is None else jnp.where(seen, wasted, 0.0).astype(jnp.float32),
            None if target_health is None else removed,
            None if target_health is None else target_health <= 0.0,
            None if target_health is None else (applied.fire if shots is None else shots).astype(jnp.float32),
            (applied.fire if shots is None else shots).astype(jnp.float32),
            in_sight,
            reloading=None if gun is None else (gun["kind"][0] != 0) & in_sight,
            order_fire=None if state.order is None else resolved_order(state)[0].fire,
            lowered=None if state.order is None or ready_at is None else ready_at > now + state.dt + SLACK,
            speed=None if state.order is None else jnp.linalg.norm(velocity[:2]),
            reload_asked=None if gun is None or state.order is None else resolved_order(state)[0].reload,
            reload_running=None if gun is None else gun["kind"][0] != 0,
            taken=taken,
            carried_out=carried_out,
            launcher_kind=state.launcher_kind,
            launcher_range=None if state.launcher_kind is None else jnp.linalg.norm(shot - target.position),
            fall_health=fall_health,
            jumped=None if before.airborne_jump is None else motion.learner.airborne_jump & ~before.airborne_jump,
            hand=None if gun is None or state.switch_times is None else gun["hand"][0],
        ),
    )


def _jump_punch(motion: _Motion) -> dict[str, Any]:
    """What a jump of the learner adds to its view punch (`viewpunch.step`): the take-off, and the steeper landing."""
    after = motion.learner.airborne_jump
    if after is None:
        return {}
    takes_off = after & ~motion.before.airborne_jump
    return {"jumped": after, "added": jnp.where(takes_off, jnp.asarray(jumping.TAKE_OFF_PUNCH, jnp.float32), 0.0)}


def _after_shots(state: Level0State, learner: MotorState, target: MotorState, shots: Any, enemy: Any) -> Any:
    """The damage that the breakables of the map have taken after the rounds of the step (None where nothing breaks):
    those on the view of a bot that fires, up to the first wall. `learner` and `target` are the bots before the kick of
    these rounds; what the rounds leave off the view by their spread is left out."""
    if state.breaking is None:
        return None
    table, m = state.breaking, state.map_id

    def met(taken: Any, shooter: MotorState, fires: Any, reach: Any, cause: str) -> Any:
        beside = jnp.zeros(2, jnp.float32) if shooter.gun is None else shooter.gun.off
        yaw, pitch = jnp.radians(shooter.yaw + beside[0]), jnp.radians(shooter.pitch + beside[1])
        ahead = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
        start = leaned_points(shooter)[0] + jnp.array([0.0, 0.0, 1.0]) * eye_height(shooter)
        fires = fires & state.has_hull & ~_over(state)
        sight = (state.sight_solid, state.sight_origin)
        hit = breakage.shot(table, m, taken, fires, start, ahead, jnp.minimum(reach, breakage.FAR), sight)
        return breakage.hurt(table, m, taken, jnp.where(hit, breakage.ONE_ROUND, 0.0), cause, values=state.play_values)

    melee = _melee_of(state)
    reach = breakage.FAR if state.gun is None else _gun_table(state).cutoff[state.gun["kit"][0]]
    if melee is not None:
        # The reach of a firearm in a table with melee weapons is 0. One hit of either breaks everything.
        reach = jnp.where(melee[0] > 0.0, melee[0], reach)
    taken = met(state.breaking_taken, learner, shots > 0, reach, "bullet")
    if enemy is not None:
        reach = state.target_gun_table.cutoff[enemy.gun["kit"][0]]
        taken = met(taken, target, enemy.shots > 0, reach, "bullet")
    return taken


def _episode_values(config: Level0Config, keys: jax.Array) -> settings.PlayValues:
    """The server's values of each episode: the owner server's, or with `Level0Config.draw_server_values` and no
    holdout each drawn from its range (`settings.SETTING_RANGES`), as `settings.sample_settings` draws them."""
    batch = keys.shape[0]
    own = settings.play_values(settings.OWNER_SERVER)
    if not config.draw_server_values or config.holdout:
        fixed: settings.PlayValues = jax.tree.map(lambda value: jnp.full(batch, value, jnp.float32), own)
        return fixed

    def draw(name: str, stream: jax.Array) -> jax.Array:
        r = settings.SETTING_RANGES[name]
        u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, SERVER_STREAM), (2,)))(stream)
        if isinstance(r.centre, int):
            other = jnp.floor(r.low + u[:, 1] * (r.high - r.low + 1.0))
        else:
            other = r.low + u[:, 1] * (r.high - r.low)
        return jnp.where(u[:, 0] < r.usual, float(r.centre), other).astype(jnp.float32)

    drawn = {
        name: draw(name, jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, i))
        for i, name in enumerate(settings.PlayValues._fields)
    }
    drawn["fall_speed_fatal"] = jnp.maximum(
        drawn["fall_speed_fatal"], drawn["fall_speed_safe"] + settings.LEAST_FALL_SPAN
    )
    return settings.PlayValues(**drawn)


def _under_water(state: Level0State, motion: _Motion, positions: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The seconds that the eyes of each bot (batch x 2) are under water after this step, and the health it costs."""

    bots = ((LEARNER, motion.learner), (TARGET, motion.target))
    heads = jnp.stack([jax.vmap(_eyes_of)(motor, positions[:, i]) for i, motor in bots], axis=1)
    below = jax.vmap(lambda one, at: drowning.submerged(jnp, state.water[one], at))(state.map_id, heads)
    under, lost = drowning.step(jnp, state.under_water, below, state.dt[:, None])
    return under.astype(jnp.float32), lost.astype(jnp.float32)


def _in_triggers(state: Level0State, positions: jax.Array, lost: jax.Array) -> tuple[jax.Array, Any]:
    """The health that each bot (batch x 2) has lost after the triggers that hurt, `lost` before them, and the new
    state of the triggers."""
    if state.hurting is None:
        return lost, None
    live = ~_over(state)[:, None] & jnp.stack([jnp.ones_like(state.has_target), state.has_target], axis=1)
    health = hullfield.FALL_FULL_HEALTH - lost
    tick = jnp.round((state.time + state.dt) / TICK).astype(jnp.int32)

    def one(m: jax.Array, *rest: Any) -> Any:
        return hurt.step(jnp, jax.tree.map(lambda table: table[m], state.hurts), *rest)

    left, hurting = jax.vmap(one)(state.map_id, positions, health, live & (health > 0.0), state.hurting, tick)
    return (lost + health - left).astype(jnp.float32), hurting


def _hurt_by_place(
    state: Level0State, motion: _Motion, positions: jax.Array, lost: jax.Array
) -> tuple[jax.Array, jax.Array, Any]:
    """The health that each bot has lost (`lost` before it) after the water and the triggers of the place it is at,
    with the state of both."""
    under, drowned = _under_water(state, motion, positions)
    lost, hurting = _in_triggers(state, positions, lost + drowned)
    return lost, under, hurting


def _speed_back(state: Level0State, fall: Any, climbs: Any) -> Level0State:
    """The speed a bullet hit took comes back with each move that ends on the ground, and not on a ladder. `fall` and
    `climbs` are those of `_step_batch`."""
    if state.slowed is None:
        return state
    ground = jnp.ones_like(state.slowed, jnp.bool_) if fall is None else fall[0] == 0.0
    ground = ground if climbs is None else ground & (climbs[0] < 0)
    ground = ground & ~_over(state)[:, None]
    return state._replace(slowed=speedfactors.recovered(state.slowed, ground, state.dt[:, None]))


@jax.jit
def _step_batch(state: Level0State, action: IntentArrays) -> StepResult:
    motion = jax.vmap(_motor_phase, in_axes=(EPISODE_AXES, 0))(state, action)
    if state.passage is not None:
        motion, doors_open = _at_doors(state, motion)
        state = state._replace(doors_open=doors_open)

    # A parked target (no target in the episode) never moves and is never seen. When no episode of the batch
    # has a target, its hull moves and the eye lines to it, a third of the step's memory traffic, are skipped.
    # Only these two small results go through the branch: on a GPU, a branch that returns the whole state
    # copies every array of it on every step.
    targets = jnp.any(state.has_target)
    if state.fall_speed is None:
        positions = jax.lax.cond(
            targets, lambda: _ground_batch(state, motion, True)[0], lambda: _ground_batch(state, motion, False)[0]
        )
        floors = positions[..., 2]
    else:
        # A falling bot also takes out the floor it falls against (`hullfield.players_fall`).
        positions, floors = jax.lax.cond(
            targets, lambda: _ground_batch(state, motion, True), lambda: _ground_batch(state, motion, False)
        )

    def sight() -> jax.Array:
        def one(s: Level0State, at: jax.Array) -> jax.Array:
            return _in_sight(s._replace(motors=s.motors._replace(position=at)))

        result: jax.Array = jax.vmap(one, in_axes=(EPISODE_AXES, 0))(state, positions)
        return result

    climbs: tuple[jax.Array, jax.Array] | None = None
    if state.climb_link is not None:
        # The learner heads for its move point; the target for its route's next point.
        heading = jnp.stack(
            [motion.applied.move_point, state.target_route[jnp.arange(positions.shape[0]), state.target_next]], axis=1
        )
        going = jnp.stack([motion.applied.has_move_point, state.has_target], axis=1)

        # The point in the next area each bot's route takes it to: a ladder is mounted by facing only when the
        # route takes it.
        def route_points(ep: Level0State) -> jax.Array:
            centers, count = episode_centers(ep), ep.area_count
            return jnp.stack(
                [
                    route_ahead(centers, count, ep.route, ep.route_at, ep.motors.position[LEARNER]),
                    route_ahead(centers, count, ep.target_route, ep.target_next, ep.motors.position[TARGET]),
                ]
            )

        ahead = jax.vmap(route_points, in_axes=(EPISODE_AXES,))(state)
        crouched = jnp.stack(_body_stances(motion), axis=1) > 0
        positions, link, time = jax.vmap(climb_ladders, in_axes=(EPISODE_AXES, 0, 0, 0, 0, 0, 0))(
            state, positions, heading, going, ahead, crouched, motion.view
        )
        climbs = (link, time)
    fall: tuple[jax.Array, jax.Array] | None = None
    landed = jnp.zeros(positions.shape[0], jnp.float32)
    if state.fall_speed is not None:
        positions, fall, landings = _falls(state, motion, positions, floors, climbs)
        landed = landings[:, LEARNER]
        lost, under, hurting = _hurt_by_place(state, motion, positions, fall[1])
        fall = (fall[0], lost)
        fall_health = fall[1][:, LEARNER] - state.fall_lost[:, LEARNER]
    else:
        # The bot lands in the tick it leaves the ledge: the health is what a fall from rest over that drop costs.
        fall_health = jumping.drop_damage(motion.before.position[:, 2] - positions[:, LEARNER, 2], state.play_values)
        if climbs is not None:
            climbing = (state.climb_link[:, LEARNER] >= 0) | (climbs[0][:, LEARNER] >= 0)
            fall_health = jnp.where(climbing, 0.0, fall_health)
    seen = jax.lax.cond(targets, sight, lambda: jnp.zeros(positions.shape[0], jnp.bool_))
    new, obs, reward, done, info = jax.vmap(
        _step_one, in_axes=(EPISODE_AXES, 0, 0, 0, None, 0, 0), out_axes=(EPISODE_AXES, 0, 0, 0, 0)
    )(_speed_back(state, fall, climbs), motion, positions, seen, targets, fall_health, landed)
    if climbs is not None:
        # An episode that has ended keeps its bots as they were, on a ladder or not.
        over = _over(state)[:, None]
        new = new._replace(
            climb_link=jnp.where(over, state.climb_link, climbs[0]),
            climb_time=jnp.where(over, state.climb_time, climbs[1]),
        )
    if state.route_at is not None:
        # An episode that has ended keeps its place on the route.
        new = new._replace(route_at=jnp.where(_over(state), state.route_at, new.route_at))
    if fall is not None:
        lost = fall[1] if info.taken is None else fall[1].at[:, LEARNER].add(info.taken)
        new = new._replace(fall_speed=fall[0], fall_lost=lost, under_water=under, hurting=hurting)
        new, info = _after_flight(state, new, info, climbs)
        # The learner's own health follows its falls and the target's rounds, and losing all of it ends the episode.
        obs = obs._replace(health=_health(lost))
        done = done | _dead(lost)
    # Like the eye lines, the exposure is read for the whole batch or not at all: inside the per-episode map
    # a branch on one episode's target would run both sides.
    exposure = jax.lax.cond(
        targets,
        lambda: jax.vmap(_exposure, in_axes=(EPISODE_AXES,))(new),
        lambda: jnp.zeros(positions.shape[0], jnp.float32),
    )
    return StepResult(
        _after_slides(state, motion, new, positions, climbs), obs._replace(exposure=exposure), reward, done, info
    )


@functools.partial(jax.jit, static_argnums=(8, 9, 17, 19))
def _reset_batch(  # noqa: PLR0917
    keys: jax.Array,
    buckets: jax.Array,
    edges: jax.Array,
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
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    ends: jax.Array,
    ladder_dt: float,
    kind_draws: jax.Array,
) -> tuple[Any, ...]:
    def one(k: jax.Array, bucket: jax.Array, kind_draw: jax.Array) -> tuple[Any, ...]:
        return _reset_one(
            k,
            centers,
            neighbors,
            counts,
            ranges,
            turn_rate,
            route_points,
            history,
            vertical,
            terrain,
            shares,
            edge_table,
            edge_count,
            bucket,
            edges,
            goal_step,
            max_steps,
            candidates,
            ends,
            ladder_dt,
            kind_draw,
        )

    result: tuple[Any, ...] = jax.vmap(one)(keys, buckets, kind_draws)
    return result
