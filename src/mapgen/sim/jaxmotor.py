"""Level 0 as pure JAX functions: one bot's intent in, its next pose out.

This is `mapgen.sim.kinematics.Motor` and `mapgen.sim.motor` written as functions of arrays, with the
same rules and the same constants: the speed limits of `mapgen.sim.limits`, the three primitives
(pie corner, peek, strafe and shoot) and a view that follows the bot's level-0 knobs: it turns at most the
smaller of `turn_rate` and the theater's turn limit toward where the target was `tracking_lag` seconds ago,
not before `reaction_time` seconds after a new aim target appeared, with an error drawn for each new target and again
after a while (`aim_corrected`): yaw with the scale `aim_spread_at` and pitch with `aim_pitch_at`
(`mapgen.sim.limits`, from `aim_spread` and the distance). The draw is a Student-t draw whose scale is an angle plus
an offset in units (without the measured aim, `MAPGEN_HUMAN_LIMITS=off` or `turn`, a normal draw).
The knobs live in the bot's `MotorState`, so each bot has its own.
When the intent carries a `view_change` (yaw and pitch, in degrees, for the tick), the bot turns its own
view instead (the operator's decision on the level-0 aim command, in `docs/design/phase-4.md`). Both the
motor's own aim and a view change turn at most the smaller of `turn_rate` and the theater's turn limit for
the bot's state (`mapgen.sim.turning`; `view_limit`). The motor holds a view change at zero for
`reaction_time` seconds after a new aim target
appears, and puts the target's `aim_spread_at` error on where the bullets go. `tracking_lag` does not act
here: it delays what the policy observes. `teacher_view_change` gives the scripted aim as a view change.
`motor_step` works on one bot; `jax.vmap` plays it over bots and rounds. The draw comes from the key, so
JAX's numbers differ from the NumPy generator's.

With a `lean` intent (the Q and E keys) and a lean state (`MotorState.lean`, None leaves leaning out), the
bot leans left or right: `lean_shot_offset` and `lean_head_offset` give how far its shot start and head move.

A bot sprints only when its speed request is above `RUN_SPEED` (a sprint order); a run order never lowers the weapon.
With the slide intent, or a crouch, a bot that has sprinted long enough slides as measured in the game
(`slide_distance`). The motor honours the slide intent whenever it is set; the level-0 environment takes it out
of every action unless the `slide` feature switch is on.

The intent is an `IntentArrays`: the fields of `mapgen.sim.intent.Intent` as arrays, with -1 for "none"
in the ids and NaN for "no requested speed".
"""

from __future__ import annotations

import json  # noqa: F401
import math  # noqa: F401
from collections.abc import Callable, Sequence  # noqa: F401
from dataclasses import dataclass, replace  # noqa: F401
from functools import cache, partial  # noqa: F401
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np  # noqa: F401

from mapgen.model.spawnsafety import EYE_HEIGHT  # noqa: F401
from mapgen.sim import gunaim, jaxcache, jumping, settings, speedfactors, stamina, theater_reads, weightmotion  # noqa: F401
from mapgen.sim._jaxmotor_kinematics import (
    _BIPOD_TEMPLATE,  # noqa: F401
    _CRAWL_ROW,  # noqa: F401
    _CROUCH,
    _HULL_HALF_HEIGHT,  # noqa: F401
    _LEAN_ROW,  # noqa: F401
    _PRONE,
    _PRONE_LIMIT,  # noqa: F401
    _SPRINT_ROW,  # noqa: F401
    _TURN_STATES,  # noqa: F401
    AIM_AGENT,
    AIM_NONE,
    AIM_POINT,
    BIPOD_EYE_SECONDS,  # noqa: F401
    BIPOD_EYE_SPEED,
    BIPOD_PITCH_LIMITS,
    BIPOD_YAW_LIMIT,
    CORRECTION_STREAM,  # noqa: F401
    CRAWL_LOWER_SECONDS,
    CRAWL_TURNS_BODY_ABOVE,
    CROUCH_EYE_HEIGHT,
    CROUCH_SECONDS,
    ENGINE_TICKS_PER_SECOND,  # noqa: F401
    EYE_ARRIVED,
    FIRE_AUTO,  # noqa: F401
    FIRE_BURST,  # noqa: F401
    FIRE_MODES,  # noqa: F401
    FIRE_SEMI,  # noqa: F401
    FIRE_WEAPON,  # noqa: F401
    FORWARD_KEY_SHARE,  # noqa: F401
    HEAD_PITCH,  # noqa: F401
    HEAD_SLOWEST,  # noqa: F401
    HEAD_SLOWS,  # noqa: F401
    HEAD_STARTS,
    HEAD_TICKS,  # noqa: F401
    KNIFE_SPRINT_RANGE,  # noqa: F401
    KNIFE_SWING_RANGE,  # noqa: F401
    LEAN_HEAD_LEFT,  # noqa: F401
    LEAN_HEAD_RIGHT,  # noqa: F401
    LEAN_LEFT,
    LEAN_MOVING_LEFT,  # noqa: F401
    LEAN_MOVING_RIGHT,  # noqa: F401
    LEAN_MOVING_SPEED,
    LEAN_NONE,
    LEAN_RIGHT,
    LEAN_SHOT_LEFT,  # noqa: F401
    LEAN_SHOT_RIGHT,  # noqa: F401
    LEAN_SPEED,
    LEAN_TICKS,
    LOW_MAGAZINE,  # noqa: F401
    MAX_VIEW_PITCH,  # noqa: F401
    MELEE_BOX_HALF,  # noqa: F401
    MELEE_HALF_ARC,  # noqa: F401
    MELEE_PAST_RANGE,  # noqa: F401
    NEVER,  # noqa: F401
    NO_PRIMITIVE,
    ORDERED_FIRE_MODES,  # noqa: F401
    PEEK,
    PIE_CORNER,
    PRONE_EYE_HEIGHT,
    PRONE_FROM_CROUCH_SECONDS,
    PRONE_RISE_WAIT_SECONDS,
    PRONE_THRESHOLD_SECONDS,
    PRONE_TO_CROUCH_SECONDS,
    PRONE_UP_SECONDS,
    PRONE_YAW_LIMIT,  # noqa: F401
    RAISE_SECONDS,
    SERVER_TICKS,  # noqa: F401
    SIGHTED_CROUCH_EYE_HEIGHT,
    SLACK,
    SLIDE_DISTANCE,
    SLIDE_END_SECONDS,  # noqa: F401
    SLIDE_END_SPEED,  # noqa: F401
    SLIDE_EYE_HEIGHT,
    SLIDE_FAST_SECONDS,  # noqa: F401
    SLIDE_FAST_SPEED,  # noqa: F401
    SLIDE_MAX_RISE,
    SLIDE_MIN_SPRINT,
    SLIDE_SECONDS,
    SLIDE_THEATER_SECONDS,  # noqa: F401
    SLIDE_THEATER_SPEED,  # noqa: F401
    STAND_EYE_HEIGHT,
    STAND_UP_SECONDS,
    STRAFE_SHOOT,
    TURN_LIMITS,
    WALL_CHECK_SECONDS,
    HitModel,
    IntentArrays,
    MotorState,
    RoundTurns,
    _asks_jump,
    _beside,
    _measured_lean_ticks,  # noqa: F401
    _measured_stance_ticks,  # noqa: F401
    _next_bipod,
    _optional_stance_seconds,
    _pellets_fired,
    _primitive_position,
    _sights_up,
    _takes_off,
    _toward,
    _wrap,
    aim_corrected,
    aim_error,
    aim_noise,
    aim_pitch_at,
    aim_spread_at,
    allowed_throws,  # noqa: F401
    armed_orders,  # noqa: F401
    bipod_view,
    body_stance,
    body_yaw,  # noqa: F401
    bot_head_limit,  # noqa: F401
    bot_head_turn,
    clamp_view,
    command,
    crouch_paced,  # noqa: F401
    crouched_eye,
    gait_limit,
    has_reacted,
    hit_box_offset,
    hit_model,  # noqa: F401
    holds_forward,
    idle_intents,
    is_behind,
    lagged_point,
    landing_damage,
    lean_head_offset,
    lean_shot_offset,
    limit_speed,
    look_at,
    loop_values,  # noqa: F401
    low_stance,
    melee_hits,
    motor_state,
    next_lean,
    pellet_sum,
    plain_shape,
    primitive_seconds,  # noqa: F401
    prone_change_limit,
    prone_yaw_change,
    scripted_command,  # noqa: F401
    scripted_reload,  # noqa: F401
    sighted_speed,
    slide_course,  # noqa: F401
    slide_curve,
    slide_distance,
    slide_met,
    slide_seconds,
    stamina_spent,
    standing_on_ladder,
    still_slides,
    to_world,
    view_fractions,
    view_limit,
    view_owned,
    view_relative_step,
    with_jump,
    with_stamina,
)
from mapgen.sim.constants import TICK  # noqa: F401
from mapgen.sim.flash import GOLDEN_FILE  # noqa: F401
from mapgen.sim.jaxguns import BODY_RADIUS  # noqa: F401
from mapgen.sim.limits import (
    AIM_FLOOR_DEG,  # noqa: F401
    AIM_HOLD_DISTANCES,  # noqa: F401
    AIM_HOLD_SECONDS,  # noqa: F401
    AIM_MAX_ERROR_DEG,  # noqa: F401
    AIM_NEAR_RANGE,  # noqa: F401
    AIM_OFFSET_UNITS,  # noqa: F401
    AIM_TAIL_DF,  # noqa: F401
    AIM_VERTICAL_OFFSET_UNITS,  # noqa: F401
    AIM_VERTICAL_RATIO,  # noqa: F401
    KNOWN_SECONDS,
    MAX_CROUCH_SPEED,  # noqa: F401
    MAX_SPEED,
    RUN_SPEED,
    SPRINT_ABOVE,
)
from mapgen.sim.motorconstants import (
    CORNER_RADIUS,  # noqa: F401
    LOOK_AHEAD_MIN,
    PEEK_HOLD,
    PEEK_OFFSET,  # noqa: F401
    PIE_SWEEP,  # noqa: F401
    SLIDE_IMPACT_SPEED,  # noqa: F401
    STRAFE_PERIOD,  # noqa: F401
    STRAFE_SPEED_FACTOR,  # noqa: F401
    TRACK_HISTORY,  # noqa: F401
)
from mapgen.sim.movement import (
    BACK_MOVE_FRACTION,  # noqa: F401
    CROUCH_WALK_SPEED,  # noqa: F401
    PRONE_SPEED,  # noqa: F401
    SIDE_MOVE_FRACTION,  # noqa: F401
    WALK_SPEED,  # noqa: F401
)
from mapgen.sim.policy import STANCES, TeamObservations, TeamOrders  # noqa: F401
from mapgen.sim.settings import DEFAULT_KNOBS, Level0Knobs  # noqa: F401
from mapgen.sim.water import SLOW_DEPTH
from mapgen.sim.water import slowed as slowed_in_water

jaxcache.configure()

PRONE_DOWN_SECONDS: Final = _optional_stance_seconds("stand.prone")


def next_eye(
    eye: Any, crouched: Any, dt: Any, prone: Any = False, remaining: Any = 0.0, *, sights: Any = None
) -> jax.Array:
    """The eye height after a step of `dt` seconds toward the prone, crouched or standing height. A change into or out
    of prone takes `PRONE_DOWN_SECONDS` or `PRONE_UP_SECONDS`. `remaining` is the time left of a change into or out of
    prone, when the caller knows it: the eye then arrives exactly at its end, so a change from or to a crouch takes its
    own time. `sights` (2: how far the sights are up before and after the step) lifts a crouched eye to
    `SIGHTED_CROUCH_EYE_HEIGHT`, in step with the sights."""
    low: Any = CROUCH_EYE_HEIGHT if sights is None else crouched_eye(sights[1])
    goal = jnp.where(prone, PRONE_EYE_HEIGHT, jnp.where(crouched, low, STAND_EYE_HEIGHT))
    seconds = jnp.where(goal < eye, CROUCH_SECONDS, STAND_UP_SECONDS)
    step = (STAND_EYE_HEIGHT - CROUCH_EYE_HEIGHT) / seconds * dt
    prone_leg = prone | (eye < CROUCH_EYE_HEIGHT - 0.5)
    prone_seconds = jnp.where(goal < eye, PRONE_DOWN_SECONDS or 0.0, PRONE_UP_SECONDS or 0.0)
    prone_step = jnp.where(
        jnp.asarray(prone_seconds) > 0.0,
        (STAND_EYE_HEIGHT - PRONE_EYE_HEIGHT) / jnp.maximum(prone_seconds, 1e-9) * dt,
        STAND_EYE_HEIGHT,
    )
    step = jnp.where(prone_leg, prone_step, step)
    timed = jnp.asarray(remaining) > SLACK
    step = jnp.where(timed, jnp.abs(goal - eye) * dt / jnp.maximum(remaining, dt), step)
    if sights is not None:
        follows = crouched & ~timed & (jnp.maximum(sights[0], sights[1]) > 0.0)
        within = (eye >= CROUCH_EYE_HEIGHT - 0.5) & (eye <= SIGHTED_CROUCH_EYE_HEIGHT + 0.5)
        step = jnp.where(follows & within, jnp.maximum(step, jnp.abs(goal - eye)), step)
    result: jax.Array = (eye + jnp.clip(goal - eye, -step, step)).astype(jnp.float32)
    return result


# The stream of a bot's key that its sway starts from, and the stamina of a bot without a bar.
_SWAY_STREAM: Final = 9173
_FULL_STAMINA: Final = 100.0


class RoundsAway(NamedTuple):
    """The rounds that a bot sends off in a step, before anybody asks what they meet. `motor_step` gives them as the
    `landing` of a bot whose rounds land later (`lands_later`), and `land_rounds` lands them."""

    view: Any  # 2: the yaw and pitch of the view, with the aim error of a bot that turns its own view
    directions: Any  # S x 2: the same for each pellet, with its spread and the kicks before it
    pellets: Any  # R x S: which pellets each round fires
    trigger: Any  # whether the bot holds the trigger
    reacted: Any  # whether it has had its reaction time on this target
    shooting: Any  # whether it can fire at the target: no slide, no sprint, no ladder


def land_rounds(  # noqa: PLR0917 - the pieces of one round
    shooter: MotorState,
    away: RoundsAway,
    foe: Any,
    hits: HitModel | None = None,
    melee: Any = None,
    through: Callable[[MotorState, Any, Any], Any] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Which of the R rounds `away` meet the bot at `foe`, and the hit group and damage (R x 2) of each. `shooter` is
    the bot that fires, at the place that the rounds leave from. A swing is one round. `hits`, `melee` and `through`
    are those of `motor_step`."""
    distance = jnp.linalg.norm(foe - shooter.position)
    yaw_t, pitch_t = look_at(shooter.position, foe)
    # Without a hit model no damage is asked for, and a round hits by the same shape.
    shape = plain_shape() if hits is None else hits
    off_target = jnp.stack([_wrap(away.view[0] - yaw_t), away.view[1] - pitch_t])
    # The share of a round's damage that the walls on its way leave (0: a wall stops it).
    passed: Any = None
    if through is not None:
        end = foe + _beside(off_target, yaw_t, distance) + jnp.array([0.0, 0.0, 1.0]) * shape.aim_height
        passed = through(shooter, end, away.trigger)
    missed = jnp.array([-1.0, 0.0])
    if melee is not None:
        from mapgen.sim import bullet_damage  # noqa: PLC0415

        touched = melee_hits(off_target[0], off_target[1], distance, melee[0])
        if passed is not None:
            touched = touched & (passed > 0.0)
        chest = jnp.float32(bullet_damage.HIT_GROUPS.index("chest"))
        landed = jnp.where(touched, jnp.stack([chest, jnp.asarray(melee[1], jnp.float32)]), missed)[None]
        return (away.reacted & touched)[None], jnp.where(away.shooting, landed, missed).astype(jnp.float32)
    if passed is not None:
        before = shape.damage_factor
        shape = shape._replace(damage_factor=passed if before is None else before * passed)
    yaw_off, pitch_off = _wrap(away.directions[:, 0] - yaw_t), away.directions[:, 1] - pitch_t
    each = jax.vmap(lambda y, p: landing_damage(shape, y, p, distance, yaw_t))(yaw_off, pitch_off)
    landed = jax.vmap(pellet_sum, in_axes=(None, 0))(each, away.pellets)
    if passed is not None:
        landed = jnp.where(passed > 0.0, landed, missed)
    # A round hits when it lands on a silhouette cell, the same shape that pays the damage.
    return away.reacted & (landed[:, 0] >= 0), jnp.where(away.shooting, landed, missed)


def motor_step(  # noqa: PLR0912, PLR0915, PLR0917
    state: MotorState,
    intent: IntentArrays,
    now: Any,
    dt: float,
    agents: Any,
    present: Any,
    walk_to: Any,
    has_walk_to: Any,
    key: jax.Array,
    wall_ahead: Any = False,
    sprint_shoot: Any = False,
    hits: HitModel | None = None,
    peek_hold: Any = None,
    turns: RoundTurns | None = None,
    climbing: Any = False,
    bipod_surface: Any = False,
    bipod_eye: Any = STAND_EYE_HEIGHT,
    bipod_seconds: Any = (0.0, 0.0),
    melee: Any = None,
    kick_ahead: Any = None,
    body_fits: Any = None,
    lean_blocked: Any = False,
    through: Callable[[MotorState, Any, Any], Any] | None = None,
    lands_later: bool = False,
    reloading: Any = False,
    slowed: Any = None,
    grounded: Any = True,
    water: Any = None,
    sights_seconds: Any = (0.0, 0.0),
    sights_ready: Any = True,
    gun_table: Any = None,
    suppression: Any = 0.0,
    gun_queued: Any = False,
    values: settings.PlayValues = settings.GAME_VALUES,
) -> MotorState:
    """Move and turn one bot for the step that ends at `now + dt`.

    With `turns` (the pellets of each round that the gun may fire in the step) the new state's `fired` and `landing`
    have a row for each of those R rounds: the caller knows how many of them the gun fired. `hits.pellet_mask` says
    which pellets the weapon fires (a model without pellets: the first). A round is on target when any fired pellet
    is, and its damage is the sum of the pellets' damage. Without `turns` the step has one round of one bullet, turned
    by the state's `punch`.

    `kick_ahead` (2) is the yaw and pitch by which the kick of the last round still turns the view between the bot's own
    turn and this step's round (`mapgen.sim.level0recoil.kick_before_shot`).

    `gun_table` (`mapgen.sim.gunaim.GunAimTable`) is that of the gun in the hands of a bot with the state of one
    (`gun`) that turns its own view: its turn moves the gun first, and the gun sways, the more the higher its
    `suppression` (0 to 100). The caller adds the gun's offset to the rounds (`mapgen.sim.gunaim.rounds`).

    `lean_blocked` says that a wall beside the bot leaves no room for the lean it asks for (`mapgen.sim.leaning`).

    With `melee` (2: a melee weapon's reach and damage) the shot is a swing: the box test of `melee_hits` replaces
    the bullet and hit-box tests (`hits` and `turns` are not read), and `landing` holds the chest group and the
    damage.

    `body_fits` (one bool for each of `STANCES`) says whether the bot's body fits where it is in each stance
    (`mapgen.sim.hullfield.body_fits`). A bot rises only to a stance that fits, and tries again in each step. A bot
    whose present body does not fit either is not held.

    A sprint needs the forward key, so a bot that owns its view and moves to its side or backward runs instead. No bot
    fires in a sprint (unless `sprint_shoot`), in a change into or out of prone, or once it has crawled for
    `CRAWL_LOWER_SECONDS`. A prone bot that holds the trigger does not move, so it can fire.

    Its rounds are tested against the place that it aims at. With `lands_later` they are not tested: the caller moves
    all bots to where the world lets them go and then lands the rounds with `land_rounds`. Until then `fired` only says
    whether the bot can fire, and `landing` holds the `RoundsAway`.

    `through` gives the share of its damage that a round of the bot (its state after the move) keeps on the way to a
    point, for the walls between; 0 stops the round. It also gets whether the bot holds the trigger: without a round
    the share is not read. Every round of the step reads the walls along the bot's view, at
    the height it aims at. Without it nothing stands in the way.

    A bot that is not `grounded` is in the air at the start of the step. With a `walk` it keeps its velocity and steers
    only a little (`mapgen.sim.weightmotion.air_step`): a stop order, a peek or a strafe does not hold it, and it starts
    no slide. The caller plays the height of its fall.
    A reload (`reloading`), raised sights and a bullet hit (`slowed`, the bot's hit factor; None: never hit) lower the
    top speed (`mapgen.sim.speedfactors`). A hit slows only a bot that stands on the ground (`grounded`).

    A bot with the state of a jump (`with_jump`) takes off when `intent.jump` asks for it and the game allows it
    (`_takes_off`). It is in the air from this step on: `airborne_jump` of the new state is set, and the caller moves
    the bot (`mapgen.sim.jumping.fly`) and clears it at the landing (`mapgen.sim.jumping.flown`). A bot in the air
    cannot go prone, and it fires as on the ground.

    A bot with `climbing` set is on a ladder and fires no round, as in the game.

    A peek holds its spot for `peek_hold` seconds (when None: the intent's `primitive_hold`, and without one
    `PEEK_HOLD`).

    A caller gives a bipod order only to a bot that holds a weapon with a bipod. A bipod order deploys where
    `bipod_surface` says the geometry allows it (`mapgen.sim.bipod.deploy`), and on a prone bot that is going down.
    It stays until the order ends or the stance changes. A move folds it, unless the bot is prone
    (`CINSWeapon::ShouldBeInBipod` in the server library; the
    engine folds on the side, back, jump and use keys, and the simulator, which has no keys, on any move). A standing
    or crouched bot deploys only when it does not move.

    `bipod_eye` is how high above its feet the eye of a bot that deploys then is.
    `bipod_seconds` (2) is how long the bipod takes to go down and to come up: the gun fires no round until then.

    `water` is how deep the bot stands in water, in units over its feet (None: out of it). Water slows it, and in water
    of `SLOW_DEPTH` or more it cannot go prone (`mapgen.sim.water`).

    With a state that has `sights`, `sights_seconds` (2) is how long the weapon takes to raise and to lower its
    sights, and `sights_ready` whether it can have them up at all (`_sights_up`).
    `gun_queued`: rounds of a burst are still to fire, which keeps a sprint from going on (``AllowPlayerSprint``).

    With a `hits` model, the state's `landing` holds the hit group and damage of the round of the step.

    `agents` (A x 3) and `present` (A) give every agent's position and whether it can be aimed at;
    `walk_to` is the point of the intent's `move_to` area when `has_walk_to`. A bot whose state has
    `weapon_ready_at` has its weapon lowered while it sprints (unless `sprint_shoot`: the weapon can fire in a
    sprint), slides, or while `wall_ahead` (a wall within the weapon's reach, read every `WALL_CHECK_SECONDS`),
    and cannot fire until `RAISE_SECONDS` after the cause ends.
    """
    pos = state.position
    asked = intent.primitive_hold if peek_hold is None else peek_hold
    hold = jnp.float32(PEEK_HOLD if asked is None else asked)
    same_primitive = (
        (intent.primitive == state.primitive)
        & (intent.primitive_side == state.primitive_side)
        & jnp.all(intent.primitive_point == state.primitive_point)
        & (hold == state.primitive_hold)
    ) | ((intent.primitive == NO_PRIMITIVE) & (state.primitive == NO_PRIMITIVE))
    since = jnp.where(same_primitive, state.primitive_since, now)
    origin = jnp.where(same_primitive, state.origin, pos)
    prone = jnp.bool_(False) if intent.prone is None else jnp.asarray(intent.prone, jnp.bool_)
    if state.airborne_jump is not None:
        # Nobody lies down in the air. A bot that already lies stays as it is.
        prone = prone & (jnp.asarray(grounded) | (state.stance == _PRONE if state.stance is not None else False))
    if water is not None:
        # Nobody goes prone in deep water; a bot that already lies stays down.
        lies = jnp.bool_(False) if state.stance is None else state.stance == _PRONE
        prone = prone & ((jnp.asarray(water) < SLOW_DEPTH) | lies)
    ordered_stance = jnp.where(prone, _PRONE, jnp.where(intent.crouch, _CROUCH, 0))
    stance_until, stance_from, stance_held = state.stance_until, state.stance_from, jnp.bool_(False)
    prone_ready_at, change_left, goes_down = state.prone_ready_at, 0.0, jnp.bool_(False)
    if state.stance is not None and prone_ready_at is not None:
        # The game refuses a stand-up or a crouch for a while after going prone, and then a stand-up for a while after
        # the player left prone for a crouch.
        waits = now < prone_ready_at - SLACK
        held = waits & (ordered_stance < state.stance)
        ordered_stance = jnp.where(held, state.stance, ordered_stance)
        if body_fits is not None:
            fits = jnp.asarray(body_fits, jnp.bool_)
            rises = (ordered_stance < state.stance) & fits[state.stance] & ~fits[ordered_stance]
            instead = jnp.where((state.stance == _PRONE) & fits[_CROUCH], _CROUCH, state.stance)
            ordered_stance = jnp.where(rises, instead, ordered_stance)
        prone = ordered_stance == _PRONE
        wait = jnp.where(state.stance == _CROUCH, PRONE_RISE_WAIT_SECONDS[1], PRONE_RISE_WAIT_SECONDS[0])
        goes_down = prone & (state.stance != _PRONE)
        crouches_up = (state.stance == _PRONE) & (ordered_stance == _CROUCH)
        prone_ready_at = jnp.where(goes_down, now + wait, prone_ready_at)
        prone_ready_at = jnp.where(crouches_up, now + PRONE_THRESHOLD_SECONDS, prone_ready_at).astype(jnp.float32)
        intent = intent._replace(crouch=ordered_stance == _CROUCH)
    if state.stance is not None and state.stance_until is not None:
        # A change into or out of prone has its own top speeds (`prone_change_limit`).
        changes = (ordered_stance != state.stance) & ((ordered_stance == _PRONE) | (state.stance == _PRONE))
        stance_from = jnp.where(changes, state.stance, state.stance_from).astype(jnp.int32)
        down = jnp.where(stance_from == _CROUCH, PRONE_FROM_CROUCH_SECONDS or 0.0, PRONE_DOWN_SECONDS or 0.0)
        up = jnp.where(ordered_stance == _CROUCH, PRONE_TO_CROUCH_SECONDS, PRONE_UP_SECONDS or 0.0)
        seconds = jnp.where(ordered_stance == _PRONE, down, up)
        stance_until = jnp.where(changes, now + seconds, state.stance_until).astype(jnp.float32)
        stance_held = now < stance_until - SLACK
        change_left = stance_until - now
    if state.landed_at is not None and state.walk is not None:
        # Back on the ground a jumper is a runner: whatever is over the run speed is gone at once.
        lands = state.landed_at >= now - SLACK
        fast = jnp.linalg.norm(state.walk.velocity)
        kept = jnp.where(lands, jnp.minimum(1.0, RUN_SPEED / jnp.maximum(fast, 1e-6)), 1.0)
        run_limit = jnp.where(lands, RUN_SPEED, state.walk.run_limit)
        state = state._replace(walk=weightmotion.Walk(state.walk.velocity * kept, run_limit))
    slide_speed, slide_time = slide_curve(state)
    in_slide = still_slides(state, now)
    takes_off = jnp.bool_(False)
    if state.airborne_jump is not None:
        takes_off = _takes_off(state, intent, now, on_ground=grounded, blocked=in_slide | jnp.asarray(climbing))
        grounded = grounded & ~takes_off
    speed = limit_speed(intent.speed, intent.crouch, prone)
    asked = jnp.where(jnp.isnan(intent.speed), jnp.inf, intent.speed)
    change_limit: Any = MAX_SPEED
    if stance_from is not None:
        change_limit = prone_change_limit(
            intent.speed, (stance_from, ordered_stance), seconds - change_left, seconds, dt
        )
        speed = jnp.where(stance_held, jnp.minimum(asked, change_limit), speed)
    # The attack button ends a sprint, and keeps one from starting.
    held = (intent.fire & ~jnp.asarray(sprint_shoot, jnp.bool_)) | jnp.asarray(gun_queued, jnp.bool_)
    speed = jnp.where(held, jnp.minimum(speed, RUN_SPEED), speed)
    aims, sights = jnp.bool_(False), state.sights
    if sights is not None:
        aims = _sights_up(
            state,
            intent,
            now,
            ready=jnp.asarray(sights_ready, jnp.bool_) & ~jnp.asarray(climbing, jnp.bool_),
            sprints=~intent.crouch & ~prone & (speed > SPRINT_ABOVE),
            changing=stance_held,
            grace=values.crawl_grace,
        )
        change = dt / jnp.maximum(jnp.asarray(sights_seconds, jnp.float32), 1e-6)
        sights = jnp.clip(sights + jnp.where(aims, change[0], -change[1]), 0.0, 1.0).astype(jnp.float32)
        # A sprint waits until they are down; the bot runs until then.
        speed = jnp.where(jnp.asarray(state.sights) > SLACK, jnp.minimum(speed, RUN_SPEED), speed)
    if water is not None:
        speed = slowed_in_water(jnp, speed, water, intent.crouch, prone)
    # With the sights the top speed drops at once, not in step with them.
    slow = speedfactors.top_speed_factor(
        reloading=reloading,
        sights=aims,
        slowed=1.0 if slowed is None else slowed,
        upright=~intent.crouch & ~prone,
        grounded=grounded,
        dt=dt,
    )

    def pace(ordered: Any) -> Any:
        """The speed a bot that orders `ordered` can make: the factors lower the top speed of the gait, so an order
        for less than that stays."""
        top = jnp.where(stance_held, change_limit, gait_limit(ordered, intent.crouch, prone))
        return jnp.minimum(ordered, top * slow)

    # A primitive runs at the run speed at most: a sprint lowers the weapon a peek needs.
    primitive_speed = pace(jnp.minimum(speed, RUN_SPEED))
    gun, holding = state.gun, jnp.bool_(False)
    if gun is not None and intent.view_change is not None:
        asks = jnp.bool_(False) if intent.breath is None else jnp.asarray(intent.breath, jnp.bool_)
        # A peek or a strafe is the movement keys.
        gun = gunaim.breathed(
            gun_table,
            gun,
            asks,
            aims & (intent.primitive == NO_PRIMITIVE),
            _FULL_STAMINA if state.stamina is None else state.stamina,
            dt,
        )
        holding = gun.held
    # Movement: a primitive replaces the walk.
    yaw_to_point, _ = look_at(origin, intent.primitive_point)
    on_path = _primitive_position(
        intent.primitive,
        intent.primitive_point,
        intent.primitive_side,
        origin,
        primitive_speed,
        now + dt - since,
        yaw_to_point,
        hold,
    )
    goal = jnp.where(intent.has_move_point, intent.move_point, walk_to)
    # A bot that holds its breath lets go of the movement keys: the game holds it with none down only.
    has_goal = (intent.has_move_point | ((intent.move_to >= 0) & has_walk_to)) & ~holding
    # Going prone from standing is a crouch first. The body goes down in the last part of the change, which takes as
    # long as the whole change of a crouched bot: from there on the weapon is down, and a bot that fires stays put.
    crouches_down = prone & stance_held & (change_left > (PRONE_FROM_CROUCH_SECONDS or 0.0) + SLACK)
    bipod_stance, pinned = state.bipod_stance, prone & intent.fire & ~crouches_down
    if bipod_stance is not None:
        # A bot walks on the ground, so a move point above or below its feet takes it nowhere.
        moves = (intent.primitive != NO_PRIMITIVE) | (has_goal & jnp.any(jnp.abs(goal - pos)[:2] > SLACK))
        bipod_stance = _next_bipod(
            bipod_stance, intent, ordered_stance, moves=moves, changing=stance_held, surface=bipod_surface
        )
    # A bipod that is down after this step holds the view near the yaw it went down with (`bipod_view`).
    deployed = None if bipod_stance is None else bipod_stance >= 0
    deploy_yaw = None if deployed is None else jnp.where(state.bipod_stance >= 0, state.bipod_yaw, state.yaw)

    def held(yaw: Any, pitch: Any) -> tuple[Any, Any]:
        if deployed is None:
            return yaw, pitch
        near = bipod_view(yaw, pitch, deploy_yaw)
        return jnp.where(deployed, near[0], yaw), jnp.where(deployed, near[1], pitch)

    speed = jnp.where(pinned, 0.0, speed)
    # Any other bot turns its view toward its way, and keeps its full speed while it does.
    owns_view = view_owned(intent, present)
    bot_turn = jnp.float32(0.0) if intent.turn_rate is None else intent.turn_rate
    view_yaw, asked_speed = state.yaw, speed
    speed = jnp.where(
        owns_view & ~holds_forward(goal - pos, view_yaw), jnp.minimum(asked_speed, RUN_SPEED), asked_speed
    )
    walked = jnp.where(pinned | ~has_goal, pos, _toward(pos, goal, pace(speed) * dt))
    if intent.view_change is not None:
        # The move is relative to the view after this tick's view change, as in a game command.
        reach = jnp.linalg.norm((walked - pos)[:2])
        if state.walk is not None:
            reach = jnp.maximum(reach, jnp.linalg.norm(state.walk.velocity) * dt)
        turn_limit = view_limit(
            ordered_stance,
            reach > 0.0,
            ~intent.crouch & ~prone & (speed > SPRINT_ABOVE) & (reach > SPRINT_ABOVE * slow * dt),
            state.turn_rate,
            dt,
            lean=state.lean,
        )
        turn_limit = jnp.where(bot_turn > 0.0, bot_turn * dt, turn_limit)
        view_yaw = _wrap(
            state.yaw + jnp.clip(jnp.asarray(intent.view_change, jnp.float32)[0], -turn_limit[0], turn_limit[0])
        )
        view_yaw, _ = held(view_yaw, state.pitch)
        speed = jnp.where(holds_forward(goal - pos, view_yaw), asked_speed, jnp.minimum(asked_speed, RUN_SPEED))
        walked = jnp.where(pinned | ~has_goal, pos, _toward(pos, goal, pace(speed) * dt))
    cap = pace(speed) * dt
    walk, on_primitive = state.walk, intent.primitive != NO_PRIMITIVE
    if walk is None:
        walked = jnp.where(owns_view, view_relative_step(pos, walked, view_yaw), walked)
    else:
        # The velocity follows the order by the weight's friction and acceleration.
        way = jnp.where(has_goal, (goal - pos)[:2], 0.0)
        left = jnp.linalg.norm(way)
        going = has_goal & (speed > 0.0)
        # A bot with no order keeps the limit of its stance: it stops by friction alone.
        # Sights up, a reload and a hit leave the gait of the order; only its top speed is lower.
        gait = gait_limit(jnp.where(going, speed, jnp.nan), intent.crouch, prone)
        # The run gait keeps some of a sprint's speed for a while. Every other gait has its own limit at once.
        runs = ~intent.crouch & ~prone & (gait == RUN_SPEED)
        start, rate = jnp.where(runs, walk.run_limit, gait), jnp.where(runs, -state.motion[2], 0.0)
        # A bot that orders the speed of its gait goes at the top speed. A slower order is for that speed.
        ordered = jnp.where(speed >= gait, jnp.inf, speed)
        if stance_from is not None:
            gait = jnp.where(stance_held, change_limit, gait)
            start, rate = jnp.where(stance_held, change_limit, start), jnp.where(stance_held, 0.0, rate)
            ordered = jnp.where(stance_held, asked, ordered)
        top = weightmotion.TopSpeed(start=start * slow, end=gait * slow, rate=rate * slow)
        wished = jnp.where(going, ordered, 0.0)

        def by_view(ahead: Any) -> Any:
            return jnp.where(owns_view, view_fractions(ahead, view_yaw), ahead)

        stop = jnp.where(intent.crouch | prone, values.stop_speed_low, weightmotion.STOP_SPEED)
        velocity, move = weightmotion.step(walk.velocity, way, wished, top, state.motion, dt, by_view, stop)
        on_goal = has_goal & (left < weightmotion.ON_GOAL)
        velocity, move = jnp.where(on_goal, 0.0, velocity), jnp.where(on_goal, way, move)
        # The height follows the part of the way that the step covers.
        covered = 1.0 - jnp.linalg.norm(way - move) / jnp.maximum(left, weightmotion.ON_GOAL)
        rise = (goal[2] - pos[2]) * jnp.where(on_goal, 1.0, jnp.maximum(covered, 0.0))
        # A point at the other end of a ladder is far over or under the floor: a step changes the height no more than
        # its length along the line to the point allows, so the bot stays by its floor until the ladder takes it.
        steep = jnp.abs(goal[2] - pos[2]) / jnp.maximum(jnp.linalg.norm(goal - pos), weightmotion.ON_GOAL)
        rise = jnp.clip(rise, -cap * steep, cap * steep)
        height = pos[2] + jnp.where(has_goal, rise, 0.0)
        walked = jnp.concatenate([pos[:2] + move, height[None]])
        # In the air the ground gives no hold: not to a walk, and not to a peek or a strafe.
        if state.airborne_jump is not None:
            # The jump has ended the sprint and keeps its speed all the same: the limit cuts it at the landing.
            jumps = state.airborne_jump | takes_off
            least = jnp.where(jumps, jnp.linalg.norm(walk.velocity), 0.0)
            top = weightmotion.TopSpeed(
                jnp.maximum(start, least), jnp.maximum(gait, least), jnp.where(jumps, 0.0, rate)
            )
        flying, flown = weightmotion.air_step(walk.velocity, way, wished, top, dt, by_view)
        velocity = jnp.where(grounded, velocity, flying)
        walked = jnp.where(grounded, walked, jnp.concatenate([pos[:2] + flown, pos[2:]]))
        on_primitive = on_primitive & grounded
        sprints = going & ~intent.crouch & ~prone & (speed > SPRINT_ABOVE)
        run_limit = jnp.where(sprints, MAX_SPEED, jnp.maximum(walk.run_limit - state.motion[2] * dt, RUN_SPEED))
    new = jnp.where(on_primitive, _toward(pos, on_path, primitive_speed * dt), walked)
    # The barrier keeps the walk compiled as it is without a slide, so the positions stay byte-identical.
    new = jax.lax.optimization_barrier(new)  # type: ignore[no-untyped-call]
    # Slide: from a sprint, the intent starts one; it runs its measured course and the bot cannot fire in it.
    uphill = has_goal & (goal[2] - pos[2] > SLIDE_MAX_RISE * jnp.linalg.norm(goal[:2] - pos[:2]))
    starts = (
        (intent.slide | intent.crouch)
        & ~prone
        & ~in_slide
        & (state.sprint_time >= SLIDE_MIN_SPRINT - SLACK)
        & grounded
        & ~uphill
    )
    if intent.slide_off is not None:
        starts = starts & ~intent.slide_off
    sliding = starts | in_slide
    slide_since = jnp.where(starts, now, state.slide_since)
    slide_origin = jnp.where(starts, pos, state.slide_origin)
    # From where the last step left it: what held it up is lost to the slide.
    elapsed = now - slide_since
    ahead = slide_distance(elapsed + dt, slide_speed, slide_time, values) - slide_distance(
        elapsed, slide_speed, slide_time, values
    )
    slid = pos + jnp.concatenate([state.heading, jnp.zeros(1)]) * ahead
    new = jnp.where(sliding, slid, new)
    # Whatever would carry it (a walk, a primitive, a slide, its weight), a pinned bot stays.
    new = jnp.where(pinned, pos, new)
    if walk is not None:
        # A primitive, a slide and a pinned bot have the velocity of the step they made.
        carried = jnp.where(on_primitive | sliding | pinned, (new - pos)[:2] / dt, velocity)
        walk = weightmotion.Walk(carried.astype(jnp.float32), run_limit.astype(jnp.float32))
    step_length = jnp.linalg.norm((new - pos)[:2])
    # A bot that slows down after a sprint no longer sprints, however fast it still is.
    sprinting = ~sliding & ~intent.crouch & ~prone & (speed > SPRINT_ABOVE)
    sprinting = sprinting & (step_length > SPRINT_ABOVE * slow * dt)
    speeds_up = ~sliding & ~intent.crouch & ~prone & (speed > SPRINT_ABOVE) & (step_length > 0.0)
    if state.airborne_jump is not None:
        # A take-off ends the sprint: the player keeps the speed in the air and has the weapon up.
        flies = state.airborne_jump | takes_off
        sprinting, speeds_up = sprinting & ~flies, speeds_up & ~flies
    sprint_time = jnp.where(speeds_up, state.sprint_time + dt, 0.0)
    left = None
    if state.stamina is not None:
        left = stamina.step(state.stamina, state.stamina_max, sprinting, dt=dt)
        left = jnp.where(takes_off, jnp.maximum(left - stamina.JUMP_TAKE, 0.0), left)
    crawl_time, crawls = state.crawl_time, jnp.bool_(False)
    if crawl_time is not None:
        crawl_time = jnp.where(prone & ~stance_held & (step_length > 0.0), crawl_time + dt, 0.0).astype(jnp.float32)
        crawls = crawl_time > values.crawl_grace + SLACK
    # A bot that goes prone lies the way it looked when it started to, and a crawl turns the body with the view. The
    # range holds from the start of the change on, also for a bot that still slides forward.
    prone_yaw, body_held = state.prone_yaw, prone & (stance_held | (step_length <= CRAWL_TURNS_BODY_ABOVE * dt))
    if prone_yaw is not None:
        prone_yaw = jnp.where(goes_down, state.yaw, prone_yaw)

    def turned(change: Any) -> Any:
        if prone_yaw is None:
            return change
        return jnp.where(body_held, prone_yaw_change(change, _wrap(state.yaw - prone_yaw)), change)

    # No weapon fires in a sprint, a prone change (after its crouch) or a crawl, with or without the lowering switch.
    banned = (sprinting & ~jnp.asarray(sprint_shoot, jnp.bool_)) | (stance_held & ~crouches_down) | crawls
    heading = jnp.where(~sliding & (step_length > 0.0), (new - pos)[:2] / jnp.maximum(step_length, 1e-9), state.heading)
    one_round = turns is None
    # Aim: the target, by agent, then point, then a peek or strafe's point.
    agent_ok = (intent.aim_at >= 0) & present[jnp.maximum(intent.aim_at, 0)]
    point_aim = intent.has_aim_point
    prim_aim = (intent.primitive == PEEK) | (intent.primitive == STRAFE_SHOOT)
    kind = jnp.where(agent_ok, AIM_AGENT, jnp.where(point_aim | prim_aim, AIM_POINT, AIM_NONE))
    target_point = jnp.where(point_aim, intent.aim_point, intent.primitive_point)
    target = jnp.where(agent_ok, agents[jnp.maximum(intent.aim_at, 0)], target_point)
    aim_id = jnp.where(kind == AIM_AGENT, intent.aim_at, -1)
    aim_point = jnp.where(kind == AIM_POINT, target_point, 0.0)
    same_aim = (kind == state.aim_kind) & (aim_id == state.aim_id) & jnp.all(aim_point == state.aim_point)
    distance = jnp.linalg.norm(target - new)
    yaw_spread = jnp.where(kind == AIM_NONE, state.aim_spread, aim_spread_at(state.aim_spread, distance))
    pitch_spread = jnp.where(kind == AIM_NONE, state.aim_spread, aim_pitch_at(state.aim_spread, distance))
    fresh = aim_error(aim_noise(key, (2,)), jnp.stack([yaw_spread, pitch_spread]))
    # An agent that it lost from view is no new target when it comes back: the bot knows it, so its reaction time does
    # not start again. A stock bot's policy keeps its own memory of its enemies.
    known = (state.known_id >= 0) & present[jnp.maximum(state.known_id, 0)]
    known = known & (now - state.known_at <= KNOWN_SECONDS + SLACK)
    returns = ~same_aim & (kind == AIM_AGENT) & known & (aim_id == state.known_id) & (bot_turn <= 0.0)
    aim_since = jnp.where(same_aim, state.aim_since, jnp.where(returns, state.known_since, now))
    # A person corrects a miss: the error at the same target is drawn again after a while, in view or not.
    unchecked = jnp.where(returns, now - state.known_at, dt)
    keeps = (same_aim | returns) & ~aim_corrected(key, unchecked, distance)
    error = jnp.where(keeps, jnp.where(returns, state.known_error, state.error), fresh)
    if intent.aim_error is not None:
        error = jnp.where(intent.aim_error[0] > 0, intent.aim_error[1:], error)
    # The target's positions, newest first; a new target starts a new history.
    kept_times = jnp.where(same_aim, jnp.roll(state.track_times, 1), jnp.nan)
    track_times = kept_times.at[0].set(jnp.where(kind != AIM_NONE, now, jnp.nan))
    track_points = jnp.roll(state.track_points, 1, axis=0).at[0].set(target)
    turning = (kind != AIM_NONE) & has_reacted(now, aim_since, state.reaction_time)
    if intent.aim_error is not None:
        # A policy that decides its own aim looks at a point at once: the point may move with an enemy at every step.
        turning = turning | ((intent.aim_error[0] > 0) & (kind == AIM_POINT))
    # A stock bot waited until it recognised its target before it chose it. Its head has no reaction time of its own.
    turning = turning | ((bot_turn > 0.0) & (kind != AIM_NONE))
    # Every other aimer, scripted or learned, turns within the same human limit for its state.
    limit = view_limit(ordered_stance, step_length > 0.0, sprinting, state.turn_rate, dt, lean=state.lean)
    limit = jnp.where(bot_turn > 0.0, bot_turn * dt, limit)

    def turn_to(to_yaw: Any, to_pitch: Any, turns_for: Any, path: Any = None) -> jax.Array:
        """The change of the view (yaw and pitch) in this step on its way to that direction."""
        change = jnp.clip(jnp.stack([_wrap(to_yaw - state.yaw), to_pitch - state.pitch]), -limit, limit)
        if intent.turn_rate is None:
            return change
        view, wanted = jnp.stack([state.yaw, state.pitch]), jnp.stack([to_yaw, to_pitch])
        head = bot_head_turn(bot_turn, turns_for, view, wanted, sighted=aims, dt=dt, path=path)
        return jnp.where(bot_turn > 0.0, head, change)

    if turns is None:
        turns = RoundTurns((jnp.zeros(2, jnp.float32) if state.punch is None else state.punch)[None], (0,), (0,))
    if kick_ahead is not None:
        turns = replace(turns, turn=turns.turn + kick_ahead)
    pellets_fired = _pellets_fired(turns, hits)
    if intent.view_change is None:
        # The point that a stock bot's head is on lags behind its target already (`mapgen.sim.jaxstock`).
        lag = jnp.where(bot_turn > 0.0, 0.0, state.tracking_lag)
        yaw_l, pitch_l = look_at(new, lagged_point(track_times, track_points, now - lag))
        # Its slow start counts for enemies only: the simulated looks at a place move with every step.
        turns_for = jnp.where(kind == AIM_AGENT, now - aim_since, HEAD_STARTS)
        path = None if intent.aim_path is None else jnp.where(kind == AIM_AGENT, intent.aim_path, 0.0)
        dyaw, dpitch = turn_to(yaw_l + error[0], pitch_l + error[1], turns_for, path)
        yaw = jnp.where(turning, state.yaw + turned(dyaw), state.yaw)
        pitch = jnp.where(turning, state.pitch + dpitch, state.pitch)
        # A bot with nothing to aim at looks along its way, up and down slopes too, as the game's path follower makes
        # it. Close to the point it walks to, it only levels its view. It keeps its view when it has nowhere to go.
        ahead = goal - new
        walks = has_goal & ~on_primitive & ~pinned & (speed > 0.0)
        near = jnp.linalg.norm(ahead) <= LOOK_AHEAD_MIN
        along = (kind == AIM_NONE) & walks & (~near | jnp.any(new != pos))
        way_yaw, way_pitch = look_at(new, goal)
        way_yaw, way_pitch = jnp.where(near, state.yaw, way_yaw), jnp.where(near, 0.0, way_pitch)
        way_turn = turn_to(way_yaw, way_pitch, HEAD_STARTS)
        yaw = jnp.where(along, state.yaw + turned(way_turn[0]), yaw)
        pitch = jnp.where(along, state.pitch + way_turn[1], pitch)
        yaw, pitch = held(yaw, pitch)
        # A pie-corner with nothing to aim at looks along the way.
        path_yaw, _ = look_at(pos, new)
        moved = jnp.any(new != pos)
        face_path = (intent.primitive == PIE_CORNER) & (kind == AIM_NONE)
        yaw = jnp.where(face_path, jnp.where(moved, path_yaw, state.yaw), yaw)
        yaw, pitch = clamp_view(yaw, pitch)
    else:
        # The bot turns its own view, within the turn limit of its state; it holds still while it reacts to a
        # new target. The target's error goes on the bullets, not on the view.
        change = jnp.clip(jnp.asarray(intent.view_change, jnp.float32), -limit, limit)
        reacting = (kind != AIM_NONE) & ~turning
        change = jnp.where(reacting, 0.0, change)
        if gun is not None:
            gun, change = gunaim.step(
                gun_table,
                gun,
                change,
                jax.random.fold_in(key, _SWAY_STREAM),
                dt,
                stance=jnp.where(prone, 2, jnp.where(intent.crouch, 1, 0)),
                speed=step_length / dt,
                stamina=_FULL_STAMINA if state.stamina is None else state.stamina,
                suppression=suppression,
                sights=0.0 if sights is None else sights,
                lean=0.0 if state.lean is None else state.lean,
                deployed=False if deployed is None else deployed,
            )
        yaw, pitch = held(*clamp_view(state.yaw + turned(change[0]), state.pitch + change[1]))
    lift = None
    if state.sights is not None and sights is not None:
        lift = jnp.stack([state.sights, sights])
        # A bipod that is down holds the eye where it is.
        lift = lift if deployed is None else jnp.where(deployed, 0.0, lift)
    lean, lean_offsets = None, None
    if state.lean is not None:
        # Prone has no lean: a prone bot is upright at once and a lean asked for does nothing.
        moving = jnp.any(jnp.abs(new - state.position)[:2] >= LEAN_MOVING_SPEED * dt)
        # The game takes no lean in these states: the player goes back upright, at the lean speed.
        refused = sprinting | sliding | stance_held
        refused = refused | jnp.asarray(climbing, jnp.bool_) | jnp.asarray(lean_blocked, jnp.bool_)
        # `CINSPlayer::CanLean`: nobody leans in the air.
        refused = refused | ~jnp.asarray(grounded, jnp.bool_)
        if bipod_stance is not None:
            refused = refused | (bipod_stance >= 0)
        if state.eye is not None:
            # A stance change runs until the eye arrives.
            low: Any = CROUCH_EYE_HEIGHT if lift is None else crouched_eye(lift[0])
            goal_eye = jnp.where(intent.crouch | sliding, low, STAND_EYE_HEIGHT)
            refused = refused | (jnp.abs(state.eye - goal_eye) > EYE_ARRIVED)
        asked = jnp.where(refused, LEAN_NONE, LEAN_NONE if intent.lean is None else intent.lean)
        lean = next_lean(state.lean, asked, dt, crouched=intent.crouch, moving=moving)
        lean = jnp.where(prone, 0.0, lean).astype(jnp.float32)
        lean_offsets = jnp.concatenate(
            [lean_shot_offset(lean, intent.crouch), lean_head_offset(lean, intent.crouch)[None]]
        ).astype(jnp.float32)
    eye = (
        None if state.eye is None else next_eye(state.eye, intent.crouch | sliding, dt, prone, change_left, sights=lift)
    )
    eye_down = None
    if deployed is not None:
        eye_down = jnp.where(state.bipod_stance >= 0, state.bipod_eye, bipod_eye).astype(jnp.float32)
        if eye is not None:
            step = BIPOD_EYE_SPEED * dt
            lowered = state.eye + jnp.clip(eye_down - state.eye, -step, step)
            eye = jnp.where(deployed & ~prone, lowered, eye).astype(jnp.float32)
    if prone_yaw is not None:
        prone_yaw = jnp.where(body_held, prone_yaw, yaw)
    # Where the rounds go: the view, the aim error of a bot that turns its own view, and the turn of each bullet.
    view = jnp.stack([yaw, pitch]) + (error if intent.view_change is not None else jnp.zeros(2, jnp.float32))
    free = ~sliding & ~banned & ~jnp.asarray(climbing, jnp.bool_)
    away = RoundsAway(
        view, view + turns.turn, pellets_fired, intent.fire, turning, intent.fire & free & (kind != AIM_NONE)
    )
    on_target: Any = jnp.bool_(True)
    landing: Any = away
    if not lands_later:
        shooter = state._replace(position=new, yaw=yaw, lean_offsets=lean_offsets, eye=eye)
        on_target, landing = land_rounds(shooter, away, target, hits, melee, through)
        landing = landing if melee is not None or hits is not None else None
        if one_round:
            # No axis of rounds.
            on_target = on_target[0]
            landing = None if landing is None else landing[0]
    ready_at, wall_blocked, wall_check_at = state.weapon_ready_at, state.wall_blocked, state.wall_check_at
    can_fire: Any = True
    if ready_at is not None:
        due = now >= wall_check_at - SLACK
        wall_blocked = jnp.where(due, jnp.asarray(wall_ahead, jnp.bool_), wall_blocked)
        wall_check_at = jnp.where(due, now + WALL_CHECK_SECONDS, wall_check_at).astype(jnp.float32)
        lowered = banned | sliding | wall_blocked
        ready_at = jnp.where(lowered, now + dt + RAISE_SECONDS, ready_at).astype(jnp.float32)
        can_fire = ~lowered & (now + dt >= ready_at - SLACK)
    bipod_ready_at = state.bipod_ready_at
    if bipod_ready_at is not None:
        was, down = state.bipod_stance >= 0, bipod_stance >= 0
        change = jnp.asarray(bipod_seconds, jnp.float32)[jnp.where(down, 0, 1)]
        bipod_ready_at = jnp.where(was != down, now + change, bipod_ready_at).astype(jnp.float32)
        can_fire = can_fire & (now + dt >= bipod_ready_at - SLACK)
    return MotorState(
        position=new,
        yaw=yaw,
        pitch=pitch,
        aim_kind=kind.astype(jnp.int32),
        aim_id=aim_id.astype(jnp.int32),
        aim_point=aim_point,
        aim_since=aim_since,
        error=error,
        known_id=jnp.where(kind == AIM_AGENT, aim_id, jnp.where(known, state.known_id, -1)).astype(jnp.int32),
        known_since=jnp.where(kind == AIM_AGENT, aim_since, state.known_since).astype(jnp.float32),
        known_at=jnp.where(kind == AIM_AGENT, now, state.known_at).astype(jnp.float32),
        known_error=jnp.where(kind == AIM_AGENT, error, state.known_error).astype(jnp.float32),
        primitive=intent.primitive.astype(jnp.int32),
        primitive_point=intent.primitive_point,
        primitive_side=intent.primitive_side.astype(jnp.int32),
        primitive_since=since,
        primitive_hold=hold,
        origin=origin,
        fired=intent.fire & on_target & free & can_fire,
        track_times=track_times,
        track_points=track_points,
        reaction_time=state.reaction_time,
        aim_spread=state.aim_spread,
        tracking_lag=state.tracking_lag,
        turn_rate=state.turn_rate,
        sprint_time=sprint_time.astype(jnp.float32),
        heading=heading.astype(jnp.float32),
        slide_since=slide_since.astype(jnp.float32),
        slide_origin=slide_origin,
        punch=state.punch,
        gun=gun,
        lean=lean,
        lean_offsets=lean_offsets,
        eye=eye,
        weapon_ready_at=ready_at,
        wall_blocked=wall_blocked,
        wall_check_at=wall_check_at,
        landing=landing,
        walk=walk,
        motion=state.motion,
        # A slide ends in a crouch, so the bot stands up from it as from any crouch.
        stance=None if state.stance is None else jnp.where(sliding, _CROUCH, ordered_stance).astype(jnp.int32),
        stance_until=stance_until,
        stance_from=stance_from,
        prone_ready_at=prone_ready_at,
        crawl_time=crawl_time,
        prone_yaw=prone_yaw,
        bipod_stance=bipod_stance,
        bipod_ready_at=bipod_ready_at,
        bipod_yaw=None
        if deploy_yaw is None or deployed is None
        else jnp.where(deployed, deploy_yaw, 0.0).astype(jnp.float32),
        bipod_eye=eye_down,
        stamina=left,
        stamina_max=state.stamina_max,
        sights=sights,
        jump_ready_at=None
        if state.jump_ready_at is None
        else jnp.where(takes_off, now + jumping.JUMP_WAIT, state.jump_ready_at).astype(jnp.float32),
        jump_held=None if state.jump_held is None else _asks_jump(intent),
        airborne_jump=None if state.airborne_jump is None else state.airborne_jump | takes_off,
        landed_at=state.landed_at,
    )


def teacher_view_change(  # noqa: PLR0917
    state: MotorState,
    intent: IntentArrays,
    now: Any,
    dt: float,
    agents: Any,
    present: Any,
    walk_to: Any,
    has_walk_to: Any,
    key: jax.Array,
) -> jax.Array:
    """The scripted aim of `intent` (its view change taken out) as a view change: the yaw and pitch change, in
    degrees, the motor's own aim makes this tick toward where the target was `tracking_lag` seconds ago, within
    the smaller of `turn_rate` and the theater's limit for the bot's state. The target's error is
    left out, because the motor adds it to where the bullets go. Given back as `view_change` with the same
    arguments, the motor's bullets go where the scripted aim sends them once the view has reached the target."""
    scripted = intent._replace(view_change=None)
    # The teacher looks at the target itself: the motor puts the target's error on the bullets.
    exact = state._replace(aim_spread=jnp.float32(0.0), error=jnp.zeros(2, jnp.float32))
    if state.gun is not None:
        # It aims the gun, along which the rounds leave, and not the view.
        yaw, pitch = clamp_view(state.yaw + state.gun.off[0], state.pitch + state.gun.off[1])
        exact = exact._replace(yaw=yaw, pitch=pitch)
    aimed = motor_step(exact, scripted, now, dt, agents, present, walk_to, has_walk_to, key)
    return jnp.stack([_wrap(aimed.yaw - exact.yaw), aimed.pitch - exact.pitch])


__all__ = [
    "AIM_AGENT",
    "AIM_NONE",
    "AIM_POINT",
    "BIPOD_PITCH_LIMITS",
    "BIPOD_YAW_LIMIT",
    "CRAWL_LOWER_SECONDS",
    "CROUCH_EYE_HEIGHT",
    "CROUCH_SECONDS",
    "LEAN_LEFT",
    "LEAN_NONE",
    "LEAN_RIGHT",
    "LEAN_SPEED",
    "LEAN_TICKS",
    "NO_PRIMITIVE",
    "PEEK",
    "PIE_CORNER",
    "PRONE_DOWN_SECONDS",
    "PRONE_EYE_HEIGHT",
    "PRONE_FROM_CROUCH_SECONDS",
    "PRONE_RISE_WAIT_SECONDS",
    "PRONE_THRESHOLD_SECONDS",
    "PRONE_TO_CROUCH_SECONDS",
    "PRONE_UP_SECONDS",
    "RAISE_SECONDS",
    "SLACK",
    "SLIDE_DISTANCE",
    "SLIDE_EYE_HEIGHT",
    "SLIDE_MAX_RISE",
    "SLIDE_MIN_SPRINT",
    "SLIDE_SECONDS",
    "STAND_EYE_HEIGHT",
    "STAND_UP_SECONDS",
    "STRAFE_SHOOT",
    "TURN_LIMITS",
    "WALL_CHECK_SECONDS",
    "IntentArrays",
    "MotorState",
    "RoundTurns",
    "body_stance",
    "command",
    "gait_limit",
    "has_reacted",
    "hit_box_offset",
    "holds_forward",
    "idle_intents",
    "is_behind",
    "lagged_point",
    "lean_head_offset",
    "lean_shot_offset",
    "limit_speed",
    "look_at",
    "low_stance",
    "motor_state",
    "motor_step",
    "next_eye",
    "next_lean",
    "sighted_speed",
    "slide_distance",
    "slide_met",
    "slide_seconds",
    "stamina_spent",
    "standing_on_ladder",
    "teacher_view_change",
    "to_world",
    "view_limit",
    "view_owned",
    "view_relative_step",
    "with_jump",
    "with_stamina",
]
