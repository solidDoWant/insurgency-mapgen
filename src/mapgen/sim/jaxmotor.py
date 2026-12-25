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

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import gunaim, jaxcache, jumping, settings, speedfactors, stamina, theater_reads, turning, weightmotion
from mapgen.sim.constants import TICK
from mapgen.sim.flash import GOLDEN_FILE
from mapgen.sim.jaxguns import BODY_RADIUS
from mapgen.sim.limits import (
    AIM_FLOOR_DEG,
    AIM_HOLD_DISTANCES,
    AIM_HOLD_SECONDS,
    AIM_MAX_ERROR_DEG,
    AIM_NEAR_RANGE,
    AIM_OFFSET_UNITS,
    AIM_TAIL_DF,
    AIM_VERTICAL_OFFSET_UNITS,
    AIM_VERTICAL_RATIO,
    KNOWN_SECONDS,
    MAX_CROUCH_SPEED,
    MAX_SPEED,
    RUN_SPEED,
    SPRINT_ABOVE,
)
from mapgen.sim.motorconstants import (
    CORNER_RADIUS,
    LOOK_AHEAD_MIN,
    PEEK_HOLD,
    PEEK_OFFSET,
    PIE_SWEEP,
    SLIDE_IMPACT_SPEED,
    STRAFE_PERIOD,
    STRAFE_SPEED_FACTOR,
    TRACK_HISTORY,
)
from mapgen.sim.movement import (
    BACK_MOVE_FRACTION,
    CROUCH_WALK_SPEED,
    PRONE_SPEED,
    SIDE_MOVE_FRACTION,
    WALK_SPEED,
)
from mapgen.sim.policy import STANCES, TeamObservations, TeamOrders
from mapgen.sim.settings import DEFAULT_KNOBS, Level0Knobs
from mapgen.sim.water import SLOW_DEPTH
from mapgen.sim.water import slowed as slowed_in_water

jaxcache.configure()

_CROUCH = STANCES.index("crouch")
_PRONE = STANCES.index("prone")
# The turn limit of each state, yaw and pitch in degrees per second, from the theater (`mapgen.sim.turning`):
# one row for each stance of `STANCES`, then sprinting (standing), crawling (prone and moving) and leaning.
_TURN_STATES = (*STANCES, "sprint", "crawl", "lean")
TURN_LIMITS = tuple((lim.yaw, lim.pitch) for lim in (turning.turn_limit(state) for state in _TURN_STATES))
_SPRINT_ROW, _CRAWL_ROW, _LEAN_ROW = len(STANCES), len(STANCES) + 1, len(STANCES) + 2
# The view of a prone player that lies still: how far it turns from the body each way, over how much of that the turn
# slows down (degrees), and the share of a turn that is left at the end.
_PRONE_LIMIT = turning.prone_limit()
PRONE_YAW_LIMIT: Final = (
    _PRONE_LIMIT.yaw_amount or 80.0,
    _PRONE_LIMIT.yaw_approach or 20.0,
    _PRONE_LIMIT.fraction or 0.0,
)
# A prone player that goes faster than this (units a second) turns its body with its view.
CRAWL_TURNS_BODY_ABOVE: Final = 1.0
# Times are float32: a wait is over when it is within this many seconds of its length.
SLACK = 1e-3

NO_PRIMITIVE, PIE_CORNER, PEEK, STRAFE_SHOOT = 0, 1, 2, 3
# The fire modes an order can name: none asked (the weapon fires in its own mode), automatic, semi-automatic (one round
# per press) and burst. A weapon that lacks the mode asked fires in its own.
FIRE_WEAPON, FIRE_AUTO, FIRE_SEMI, FIRE_BURST = -1, 0, 1, 2
FIRE_MODES: Final = 4
# The modes that level 1 orders, and so the ones that level 0 is trained with. "The weapon's own" is the mode the gun
# starts in (`mapgen.sim.guns.Gun.start_mode`): automatic for every gun that has it, so automatic is no separate choice.
ORDERED_FIRE_MODES: Final = (FIRE_WEAPON, FIRE_SEMI, FIRE_BURST)
AIM_NONE, AIM_AGENT, AIM_POINT = 0, 1, 2

# The slide, as measured in the engine on flat ground and down a 15 degree slope (the same for every weapon):
# 136.7 units in 0.531 s, at 270 units per second. The game gives a slide a speed and a length by the weight of the kit
# (`weightmotion.SLIDE_SPEED` and `SLIDE_SECONDS`), and moves the player at up to 1.5 times that speed
# (`player_slide_speedfrac_max`). The slide was measured with the stock theater, whose slide values are not known. It
# fits a theater speed of 180 (1.5 x 180 = 270 units/s) and 0.5 s (and a tick or two). A kit with other values slides on
# the same course at its own speed, and the fast part lasts longer by its extra time. The TUG theater gives no item a
# weight, so on its server every kit has the values of the light end: 240 and 0.6 s.
SLIDE_SECONDS = 0.531
SLIDE_DISTANCE = 136.7
SLIDE_FAST_SPEED = 270.0
SLIDE_FAST_SECONDS = 0.4
SLIDE_END_SECONDS = SLIDE_SECONDS - SLIDE_FAST_SECONDS
SLIDE_END_SPEED = (SLIDE_DISTANCE - SLIDE_FAST_SPEED * SLIDE_FAST_SECONDS) / SLIDE_END_SECONDS
# The game's formula (`CINSGameMovement::CheckParameters`): the slide speed of the weight times
# `player_slide_speedfrac_max`, and in the last `player_slide_warmup_interval` of the slide straight down to
# `player_slide_speedfrac_warmup` times it. The course above was measured with the game's values of the three, so a
# server's value changes it by the ratio of the formula.
SLIDE_THEATER_SPEED, SLIDE_THEATER_SECONDS = 180.0, 0.5


def loop_values(game: settings.GameSettings) -> settings.PlayValues:
    """`settings.play_values` of `game` as the arrays that a compiled step takes as inputs."""
    return settings.PlayValues(*(jnp.float32(value) for value in settings.play_values(game)))


def slide_course(values: settings.PlayValues = settings.GAME_VALUES) -> tuple[Any, Any, Any]:
    """(fast speed, end speed, seconds at the end speed) of the measured slide on a server with `values`."""
    game = settings.GAME_VALUES
    top = values.slide_speedfrac_max / game.slide_speedfrac_max
    low = (values.slide_speedfrac_max + values.slide_speedfrac_warmup) / (
        game.slide_speedfrac_max + game.slide_speedfrac_warmup
    )
    tail = jnp.minimum(SLIDE_END_SECONDS * (values.slide_warmup_interval / game.slide_warmup_interval), SLIDE_SECONDS)
    return SLIDE_FAST_SPEED * top, SLIDE_END_SPEED * low, tail


# The eye height of a sliding player, above the origin; the player ends the slide crouched.
SLIDE_EYE_HEIGHT = 44.0
# A slide needs 1.2 s since the sprint began (`slide/min_sprint_time`), on the ground and not uphill
# (`CINSPlayer::CanStartSliding`). The sprint begins with its order, not at the sprint speed: measured players slid 77
# server ticks (1.203 s) after the sprint key and not after 76, also when they ran before.
# Uphill (`IsSlideUpHill`) means that the hull, lifted by 1 unit, hits something on the way of one server tick. The
# motor reads it off the slope of the way to its goal, at the sprint speed (12.5 degrees).
# The game also lets a slide start up to 0.08 s after the sprint's end (`slide/post_sprint_grace`): in the simulator,
# the step in which the sprint stops. No pause between slides exists, but the next one needs a new sprint. The motor
# keeps the bot's height; what the world does to a slide ends it afterwards (`slide_met`).
SLIDE_MIN_SPRINT = 1.2  # seconds since the order to sprint
SLIDE_MAX_RISE = 1.0 / (MAX_SPEED / 64.0)  # units up for each unit along

# Forced weapon lowering (the weapon-lowering switch of the level-0 environment). The game lowers a weapon while its
# bearer sprints or slides, or while a wall is within the weapon's reach of the eye; the weapon fires again the
# view model's fade-in time after the cause ends (0.2 s for every weapon the simulator uses). A wall block is
# read every `WALL_CHECK_SECONDS`, so it clears up to that long after the wall leaves the sweep.
RAISE_SECONDS: Final = 0.2
WALL_CHECK_SECONDS: Final = 0.1
NEVER = -1e9
# Lean, measured in the engine with a puppet that leans fully, standing and crouched (prone has no lean), in
# units to the player's left (y) and up (z): where the shot starts and where the head hit box is, against the
# same player upright. They match the theater's lean offsets (14 and 27 standing, 11 and 25 crouched). The eye
# position the engine reports does not move with a lean.
LEAN_SHOT_LEFT: Final = ((14.0, -11.0), (11.0, -2.0))  # (y, z) by stance: standing, crouched
LEAN_SHOT_RIGHT: Final = ((-27.0, -11.0), (-25.0, -2.0))
LEAN_HEAD_LEFT: Final = (16.73, 9.85)
LEAN_HEAD_RIGHT: Final = (-29.66, -30.0)
# A full lean takes `lean.<stance>.<side>.ticks` ticks of the engine's 64 a second (the same standing and
# crouched, on both sides), read from the golden file so the value is not typed in. LEAN_SPEED is the share of a
# full lean made in a second. Between upright and a full lean the offsets are taken as linear.
ENGINE_TICKS_PER_SECOND: Final = 64


def _measured_lean_ticks() -> int:
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    ticks = {
        int(v["expected"]) for v in values if str(v["name"]).startswith("lean.") and str(v["name"]).endswith(".ticks")
    }
    moving = {t for t in ticks if t > 0}
    if len(moving) != 1:
        raise ValueError(f"the golden lean rows disagree on the ticks of a full lean: {sorted(ticks)}")
    return moving.pop()


LEAN_TICKS: Final = _measured_lean_ticks()
LEAN_SPEED: Final = ENGINE_TICKS_PER_SECOND / LEAN_TICKS
LEAN_LEFT, LEAN_NONE, LEAN_RIGHT = -1, 0, 1
# How far a player that moves can lean, as a share of the full lean, by stance (standing, crouched): the theater's
# `lean_left_moving_offset_stance` over `lean_left_offset_stance`, and the same for the right side. The game counts a
# player as moving from `LEAN_MOVING_SPEED` along either map axis (`UTIL_IsMoving`).
LEAN_MOVING_LEFT: Final = (8.0 / 14.0, 5.0 / 11.0)
LEAN_MOVING_RIGHT: Final = (12.0 / 27.0, 8.0 / 25.0)
LEAN_MOVING_SPEED: Final = 1.0
# The eye above the origin standing and crouched (`mapgen.sim.map.EYE_HEIGHT` and `mapgen.model.exposure.
# CROUCH_EYE_HEIGHT`).
STAND_EYE_HEIGHT: Final = EYE_HEIGHT
CROUCH_EYE_HEIGHT: Final = 44.0
# With the sights up (`UTIL_PlayerViewOffset`; the game's own bots fired from it in 1,854 of 2,197 crouched rounds).
SIGHTED_CROUCH_EYE_HEIGHT: Final = 53.0


def _measured_stance_ticks(change: str) -> int:
    """The engine's ticks from the press (``stand.crouch``) or the release (``crouch.stand``) of crouch until the eye
    stops moving: ``stance_ticks.<weapon>.<change>.ticks`` of the golden file, which must agree for every weapon."""
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    ticks = {
        int(v["expected"])
        for v in values
        if str(v["name"]).startswith("stance_ticks.") and str(v["name"]).endswith(f".{change}.ticks")
    }
    if len(ticks) != 1 or min(ticks) <= 0:
        raise ValueError(f"the golden stance rows give no single tick count for {change}: {sorted(ticks)}")
    return ticks.pop()


def _optional_stance_seconds(change: str) -> float | None:
    """The seconds of a stance change from the golden file's ``stance_ticks.<weapon>.<change>.ticks`` rows, or None
    while the engine has not been asked (the prone changes). The rows must agree for every weapon."""
    values = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    ticks = {
        int(v["expected"])
        for v in values
        if str(v["name"]).startswith("stance_ticks.") and str(v["name"]).endswith(f".{change}.ticks")
    }
    if not ticks:
        return None
    if len(ticks) != 1 or min(ticks) <= 0:
        raise ValueError(f"the golden stance rows give no single tick count for {change}: {sorted(ticks)}")
    return ticks.pop() / ENGINE_TICKS_PER_SECOND


# The seconds a stance change takes in the engine: crouching (the eye going down) and standing up (going up). The
# simulator moves the eye at an even speed between its two heights over that time.
CROUCH_SECONDS: Final = _measured_stance_ticks("stand.crouch") / ENGINE_TICKS_PER_SECOND
STAND_UP_SECONDS: Final = _measured_stance_ticks("crouch.stand") / ENGINE_TICKS_PER_SECOND

# The eye of a prone player above its origin: the prone view height of the engine's view vectors (`g_InsViewVectors`,
# set by a static initializer of `server_srv.so`, sha256 `mapgen.sim.hullfield.HULL_SOURCE_SHA256`; the same vectors
# give 69 standing and 44 crouched). The hull is 24 high there, the one `mapgen.sim.hullfield` uses.
PRONE_EYE_HEIGHT: Final = 16.0
# The seconds going prone and getting up from prone take, from the golden file's ``stance_ticks.<weapon>.stand.prone``,
# ``crouch.prone`` and ``prone.stand`` rows. The theater has no number for them. A change with no row is None and
# takes no time.
PRONE_DOWN_SECONDS: Final = _optional_stance_seconds("stand.prone")
PRONE_UP_SECONDS: Final = _optional_stance_seconds("prone.stand")
# Going prone from a crouch has its own row.
PRONE_FROM_CROUCH_SECONDS: Final = _optional_stance_seconds("crouch.prone")
# Getting up into a crouch: a static read of the server library, not measured.
PRONE_TO_CROUCH_SECONDS: Final = 0.5
# The game refuses to leave prone until this long after the prone change began, and to stand up from a crouch until this
# long after the player left prone for it (`CINSPlayer::CanChangeStance` with the timer of `UTIL_ProneThreshold`; a
# prone player that stands up in one go does not wait again). The game changes one stance at a time, so a standing
# player crouches first and the wait starts then. The two waits, from standing and from crouched, are 69 and 55 engine
# ticks; the measured ones are 69 and, by presses 2 ticks apart, 56.
PRONE_THRESHOLD_SECONDS: Final = 0.85
PRONE_RISE_WAIT_SECONDS: Final = (CROUCH_SECONDS + PRONE_THRESHOLD_SECONDS, PRONE_THRESHOLD_SECONDS)
# A crawl longer than this lowers the weapon (`sv_crawl_grace_timer`): the game's value, a server's is in `PlayValues`.
CRAWL_LOWER_SECONDS: Final = settings.GAME_VALUES.crawl_grace
# The share of a move that must point along the view for the forward key to be down, as the driving plugin presses it
# (`mapgen_drive.inc`). The game sprints only with that key.
FORWARD_KEY_SHARE: Final = 0.1


class IntentArrays(NamedTuple):
    """`Intent` as arrays; a leading axis of players, or none for one bot."""

    move_to: Any  # nav area id or -1
    crouch: Any
    aim_at: Any  # agent id or -1
    fire: Any
    has_move_point: Any
    move_point: Any  # 3
    has_aim_point: Any
    aim_point: Any  # 3
    speed: Any  # NaN for none
    primitive: Any  # NO_PRIMITIVE, PIE_CORNER, PEEK or STRAFE_SHOOT
    primitive_point: Any  # 3
    primitive_side: Any  # -1 or 1
    reload: Any  # asks for a reload
    throw_kind: Any  # index into `mapgen.sim.explosive_use.KINDS` or -1
    throw_area: Any  # nav area id or -1
    slide: Any  # asks for a slide: honoured from a sprint of `SLIDE_MIN_SPRINT` seconds, off when the switch is off
    # 2: the yaw and pitch change, in degrees, the bot asks for this tick. `None` (no leaves in the pytree): the
    # motor turns the view toward the aim target itself. The default keeps every caller that sets no view change
    # on the same compiled code.
    view_change: Any = None
    # LEAN_LEFT, LEAN_NONE or LEAN_RIGHT (int32). `None` (no leaves): no lean asked; a leaning bot comes upright.
    lean: Any = None
    # The hit group the bot aims at (an index into `bullet_damage.HIT_GROUPS`); `None` (no leaves): the chest. It
    # only matters with the bullet-damage switch on.
    aim_group: Any = None
    # The weight of time against risk the order carries, in [0, 1] (`mapgen.sim.level1env.URGENCIES`); `None` (no
    # leaves): no urgency, the same compiled code as before. Only the scripted level 0 receives it for now:
    # nothing builds a learned level 0's `obs.urgency` from it.
    urgency: Any = None
    # True where the stage's `slide` switch is off: no slide starts, neither one asked for nor a crouch from a
    # sprint. `None` (no leaves): slides allowed, the same compiled code as before.
    slide_off: Any = None
    # 3: 1 where the bot's policy decides how far its aim is off (a stock bot's), then the yaw and pitch of that error
    # in degrees; 0 where the motor draws it. `None` (no leaves): the motor draws it for every bot.
    aim_error: Any = None
    # `HEAD_TICKS` x 2: where in each server tick of the step lies the point that a stock bot's head turns to, in
    # degrees of yaw and pitch from where it lies at the end. For an enemy only. `None` (no leaves): it stands still.
    aim_path: Any = None
    # It keeps its sights down where the rule for scripted bots (`level0order.sights_wanted`) raises them: a stock bot
    # that retreats and has not pressed its aim button. `None` (no leaves): the rule alone.
    hip: Any = None
    # How fast a stock bot turns its head at most, degrees a second (`bot_head_limit`); 0 for a person. `None` (no
    # leaves): everybody is one.
    turn_rate: Any = None
    # The bot asks to put its launcher away or take it out again (`Level0Config.launcher`); `None` (no leaves): no
    # switch asked, the same compiled code as before.
    switch: Any = None
    # The fire mode the order asks for (`FIRE_AUTO`, `FIRE_SEMI` or `FIRE_BURST`; `FIRE_WEAPON`: the weapon's own). A
    # weapon without the mode fires in its own. `None` (no leaves): no ask, the same compiled code as before.
    fire_mode: Any = None
    # The nav area the bot's route goes to after `move_to` (-1: none), set by level 1's route skill. The motor never
    # reads it; a learned level 0 reads it as its lookahead (`mapgen.sim.level0io.lookahead_input`). `None` (no
    # leaves): no further area, the same compiled code as before.
    move_next: Any = None
    # The place in its gun list of the gun that the bot asks for (`mapgen.sim.jaxbatch.JaxEngagement`, ``switch_to``; -1
    # keeps the gun in hand); `None` (no leaves): no switch asked, the same compiled code as before.
    switch_to: Any = None
    # The bot asks to lie prone (it overrides `crouch`); `None` (no leaves): no prone asked, the same compiled code as
    # before. Prone has no lean, no slide and no sprint.
    prone: Any = None
    # The bot's bipod is ordered down (`mapgen.sim.bipod`); `None` (no leaves): no order, the same compiled code as
    # before.
    bipod: Any = None
    # The seconds a peek holds its spot; `None` (no leaves): `PEEK_HOLD`, the same compiled code as before.
    primitive_hold: Any = None
    # The bot presses use, to take the item its pickup order names (`mapgen.sim.level0order.with_use`); `None` (no
    # leaves): no press, the same compiled code as before.
    use: Any = None
    # The bot presses the jump key; `None` (no leaves): the jump switch is off.
    jump: Any = None
    # The bot holds the key that holds its breath (`mapgen.sim.gunaim.breathed`); `None` (no leaves): no bot whose gun
    # points beside its view.
    breath: Any = None
    # The bot holds the aim button, which raises the sights (`mapgen.sim.sights`); `None` (no leaves): no sights in
    # play, the same compiled code as before.
    sights: Any = None
    # The bot asks to set off its lying charge (`mapgen.sim.jaxexplosives`); `None` (no leaves): no ask, the same
    # compiled code as before.
    detonate: Any = None
    # The bot holds the plant button of its charge down: where it looks at a surface close enough, the charge sticks
    # there; and it presses use on its own lying charge, to take it back. `None` (no leaves): no ask, the same compiled
    # code as before.
    plant: Any = None
    take_back: Any = None


def idle_intents(players: int) -> IntentArrays:
    """The empty intent of every one of `players` bots: stand still and look nowhere."""
    zeros = jnp.zeros((players, 3), jnp.float32)
    return IntentArrays(
        move_to=jnp.full(players, -1, jnp.int32),
        crouch=jnp.zeros(players, jnp.bool_),
        aim_at=jnp.full(players, -1, jnp.int32),
        fire=jnp.zeros(players, jnp.bool_),
        has_move_point=jnp.zeros(players, jnp.bool_),
        move_point=zeros,
        has_aim_point=jnp.zeros(players, jnp.bool_),
        aim_point=zeros,
        speed=jnp.full(players, jnp.nan, jnp.float32),
        primitive=jnp.zeros(players, jnp.int32),
        primitive_point=zeros,
        primitive_side=jnp.ones(players, jnp.int32),
        reload=jnp.zeros(players, jnp.bool_),
        throw_kind=jnp.full(players, -1, jnp.int32),
        throw_area=jnp.full(players, -1, jnp.int32),
        slide=jnp.zeros(players, jnp.bool_),
    )


def allowed_throws(intents: IntentArrays, counts: Any) -> IntentArrays:
    """The intents with each throw the bot cannot make taken out: a kind it holds none of (`counts` is
    P x len(KINDS), the explosives each bot carries), or a throw with no kind or no area."""
    kind = intents.throw_kind
    held = jnp.take_along_axis(counts, jnp.maximum(kind, 0)[:, None], axis=1)[:, 0] > 0
    ok = (kind >= 0) & (intents.throw_area >= 0) & held
    return intents._replace(
        throw_kind=jnp.where(ok, kind, -1).astype(jnp.int32), throw_area=jnp.where(ok, intents.throw_area, -1)
    )


def command(intents: IntentArrays, *, requests: bool = False) -> TeamOrders:
    """Level 0's command for a team's intents: the move, stance, aim and fire pass through. With `requests`
    the reload, throw, charge and weapon-switch intents pass through too, which marks the team as one that asks for
    its reloads; without it they stay `None` and the guns reload on their own."""
    extra = (
        {
            "reload": intents.reload,
            "throw_kind": intents.throw_kind,
            "throw_area": intents.throw_area,
            "switch_to": intents.switch_to,
            "detonate": intents.detonate,
            "plant": intents.plant,
            "take_back": intents.take_back,
        }
        if requests
        else {}
    )
    return TeamOrders(
        move_area=intents.move_to.astype(jnp.int32),
        stance=jnp.where(intents.crouch, _CROUCH, 0).astype(jnp.int32),
        aim_agent=intents.aim_at.astype(jnp.int32),
        fire=intents.fire,
        aim_group=None if intents.aim_group is None else intents.aim_group.astype(jnp.int32),
        **extra,
    )


# Our scripted bots with no enemy in sight reload a gun with this share of its magazine or less. The game's own bots do
# so only when one round or none is left (`CINSNextBot::ShouldReload`).
LOW_MAGAZINE: Final = 0.5


def scripted_reload(obs: TeamObservations, share: float = LOW_MAGAZINE) -> Any:
    """Which bots of a scripted team order a reload now (P), or None where the guns reload by themselves.

    A bot reloads a gun it believes dry, and with no enemy in sight one that has `share` of its magazine or less, or its
    last round of several. It goes by its own count of the
    rounds, as a learned bot does; a gun that clicks empty sets the count to 0. It asks for none during a reload: the
    order would start another one as soon as the full gun has fired a round. Before the first tick no gun has a size or
    a count yet, and such a gun is not dry."""
    if obs.magazine_size is None:
        return None
    rounds = jnp.round(obs.ammo_estimate)
    low = (rounds <= share * obs.magazine_size) | ((rounds <= 1) & (obs.magazine_size > 1))
    return ((rounds <= 0) | (low & ~obs.enemies.any(axis=1))) & (obs.magazine_size > 0) & ~obs.reloading


# A bot of the server with a knife in hand sprints at a target farther than this and jogs at a nearer one
# (`ins_bot_knives_only_sprint_range`, read in `CINSBotAttackMelee::Update`).
KNIFE_SPRINT_RANGE: Final = 360.0
# It starts to swing this far from its target, before the knife can reach it (`CINSNextBot::GetMaxAttackRange`).
KNIFE_SWING_RANGE: Final = 150.0


def armed_orders(obs: TeamObservations, orders: TeamOrders, *, busy: Any = False) -> TeamOrders:
    """`orders` of a scripted or a stock bot with the weapon that a bot of the server takes in a fight. It changes to
    its next gun when the one in hand has no round left, and to its knife when no gun has one. With the knife in hand
    it runs at the nearest enemy it sees and swings when it is near (`CINSBotAttackMelee::Update`). A `busy` bot has
    its hands on something else, a launcher: it does neither."""
    if obs.best_gun is None:
        return orders
    seen = obs.enemies.any(axis=1) & obs.alive & ~jnp.asarray(busy)
    squared = jnp.where(obs.enemies, obs.squared_distance, jnp.inf)
    nearest = squared.argmin(axis=1).astype(jnp.int32)
    apart = jnp.sqrt(squared.min(axis=1))
    orders = orders._replace(switch_to=jnp.where(seen, obs.best_gun, -1).astype(jnp.int32))
    knife = obs.swing_reach > 0
    attacks = knife & seen
    out = orders._replace(
        move_area=jnp.where(attacks, obs.agent_area[nearest], orders.move_area).astype(jnp.int32),
        stance=jnp.where(attacks, 0, orders.stance).astype(jnp.int32),
        aim_agent=jnp.where(attacks, nearest, orders.aim_agent).astype(jnp.int32),
        fire=jnp.where(knife, attacks & (apart < KNIFE_SWING_RANGE), orders.fire),
    )
    if orders.aim_error is not None:
        out = out._replace(aim_error=jnp.where(attacks[:, None], 0.0, orders.aim_error))
    if orders.aim_path is not None:
        out = out._replace(aim_path=jnp.where(attacks[:, None, None], 0.0, orders.aim_path))
    if orders.hurry_over is not None:
        out = out._replace(hurry_over=jnp.where(attacks, KNIFE_SPRINT_RANGE, orders.hurry_over))
    return out


def scripted_command(intents: IntentArrays, obs: TeamObservations) -> TeamOrders:
    """`command` for a scripted team, with the reloads that it orders and the weapon that it takes."""
    return armed_orders(obs, command(intents)._replace(reload=scripted_reload(obs)))


class MotorState(NamedTuple):
    """One bot's pose and the memory of its aim and primitive."""

    position: Any  # 3
    yaw: Any
    pitch: Any
    aim_kind: Any  # AIM_NONE, AIM_AGENT or AIM_POINT
    aim_id: Any
    aim_point: Any  # 3
    aim_since: Any
    error: Any  # 2: yaw and pitch error of the current target
    known_id: Any  # the agent the bot last aimed at, -1 for none: it stays known for `KNOWN_SECONDS`
    known_since: Any  # when it began to aim at that agent
    known_at: Any  # when it last aimed at that agent
    known_error: Any  # 2: the error it had then
    primitive: Any
    primitive_point: Any  # 3
    primitive_side: Any
    primitive_since: Any
    primitive_hold: Any  # seconds the current primitive holds its spot; a new hold restarts it
    origin: Any  # 3: where the current primitive began
    fired: Any
    track_times: Any  # TRACK_HISTORY: times of the aim target's last positions, newest first, NaN when empty
    track_points: Any  # TRACK_HISTORY x 3
    reaction_time: Any  # the level-0 knobs of `mapgen.sim.settings.Level0Knobs`
    aim_spread: Any
    tracking_lag: Any
    turn_rate: Any
    sprint_time: Any  # seconds since the sprint that goes on was ordered: the bot moves, and may still speed up
    heading: Any  # 2: the direction of the bot's last move
    slide_since: Any  # when the last slide began, NaN for none yet
    slide_origin: Any  # 3: where it began
    # 2: yaw and pitch, in degrees, that turn the bullets away from the view (a gun's aim punch and spread); None for a
    # bot whose bullets go along its view
    punch: Any = None
    # How far the bot leans: -1 full left to 1 full right; None for a bot that never leans (the lean switch is off).
    lean: Any = None
    # 3: the lean's shot start (y to the left, z up) and head (y to the left) offsets in the stance of the last step,
    # in units; None with `lean`.
    lean_offsets: Any = None
    # The height of the bot's eye above its origin, which a stance change moves between the standing and the
    # crouched height over `CROUCH_SECONDS` (down) or `STAND_UP_SECONDS` (up); None for a bot whose eye is always
    # the standing one (the crouch switch is off).
    eye: Any = None
    # With the weapon-lowering switch (None without it, so the motor is as before): when the weapon can fire next
    # (it is lowered while this is later than the end of the step), the wall block as of the last check, and when the
    # next check is due.
    weapon_ready_at: Any = None
    wall_blocked: Any = None
    wall_check_at: Any = None
    # 2: the hit group (an index into `bullet_damage.HIT_GROUPS`, `bullet_hits.MISS` for none) and the health points
    # that the round of the step takes, 0 when no round left; None for a bot without a hit model.
    landing: Any = None
    # Where the gun of a bot that stands for a person points beside its view (`mapgen.sim.gunaim.GunAim`); None for a
    # bot whose rounds leave along its view, as those of the game's own bots do.
    gun: Any = None
    # With the weight-motion switch (None without it, so the walk is as before): the bot's velocity and run limit
    # (`weightmotion.Walk`), and its (acceleration, friction, fall of the run limit) at the weight it carries
    # (`weightmotion.curves_at`). A bot with no goal then coasts to a stop.
    walk: Any = None
    motion: Any = None
    # With prone in play (None without it): the stance last asked (an index into `STANCES`), the time a change into or
    # out of prone ends, and the stance the last change left. During the change the bot's top speed goes from the one
    # of the old stance to the one of the new.
    stance: Any = None
    stance_until: Any = None
    stance_from: Any = None
    # With `stance`: the time before which a prone bot cannot leave prone, and a bot that left prone for a crouch cannot
    # stand up (`PRONE_RISE_WAIT_SECONDS`).
    prone_ready_at: Any = None
    # With `stance`: the seconds the bot has crawled without a break (`CRAWL_LOWER_SECONDS`).
    crawl_time: Any = None
    # With `stance` (None: no limit): the way a prone bot's body points, in degrees. From the moment it goes down, a bot
    # that does not crawl turns its view only within a range around it (`prone_yaw_change`).
    prone_yaw: Any = None
    # With a bipod weapon in play (None without it): the stance the bipod was deployed in (an index into `STANCES`),
    # -1 while it is folded.
    bipod_stance: Any = None
    # With `bipod_stance`: the time from which the gun fires again after its bipod went down or came up.
    bipod_ready_at: Any = None
    # With `bipod_stance`: the yaw of the view when the bipod went down, which the view stays near (`bipod_view`).
    bipod_yaw: Any = None
    # With `bipod_stance`: the height of the eye above the feet while the bipod is down (`mapgen.sim.bipod.deploy`).
    bipod_eye: Any = None
    # With stamina in play (`with_stamina`; None without it): the sprint stamina left and the full bar of the carried
    # weight (`mapgen.sim.stamina`).
    stamina: Any = None
    stamina_max: Any = None
    # With the sights in play (None without them): how far they are up, from 0 (at the hip) to 1.
    sights: Any = None
    # With the jump in play (`with_jump`; None without it): the time from which the bot can jump again, whether its last
    # intent asked for a jump, whether it is in the air by a jump, and when it last landed from one (`NEVER`: not yet).
    jump_ready_at: Any = None
    jump_held: Any = None
    airborne_jump: Any = None
    landed_at: Any = None


class HitModel(NamedTuple):
    """What the motor needs to turn a landing point into a hit group and damage (the arrays of a
    `bullet_hits.HitGroupMap` and of a one-weapon `bullet_hits.DamageTable`, as device arrays), for a target in one
    stance wearing one armour."""

    cells: Any  # (V * S) x H x W hit group indices
    left: float
    bottom: float
    step: float
    distances: Any  # 1 x P
    damages: Any  # 1 x P
    factors: Any  # 1 x G
    stance: Any  # the target's stance index in `bullet_hits.STANCES`
    aim_height: Any  # units above the target's origin that the bot aims at
    armour: Any  # G: the armour's damage factor of each hit group (1 for none)
    # With a per-episode loadout (else None): the row of `distances`, `damages` and `factors` that the episode's
    # shooter fires, as an int, and the armour factors of every armour the episode may draw (N x G).
    shooter: Any = None
    armours: Any = None
    # With a drawn weapon (else None): the episode's damage factor, applied to a hit's damage before the cap at full
    # health (`mapgen.sim.bullet_hits.jax_health_taken`).
    damage_factor: Any = None
    # With pellets (else None, one bullet a round): the pellets of each shooter row (R), and, for an episode, which of
    # the `len(pellet_axis)` pellet slots its round fires (`pellet_mask`, set from the picked row).
    pellet_counts: Any = None
    pellet_axis: Any = None
    pellet_mask: Any = None
    # W: the distance past which each weapon row's round misses (inf without one); None: no row has a limit.
    max_ranges: Any = None
    # R (bool): whether armour acts on each weapon row's round (None: on all). A launcher's blast ignores armour.
    armour_acts: Any = None
    # 2: where the bot aims on a target it sees from the side, across (on the side map's axis) and up from its origin.
    side_aim: Any = None
    # The yaw of the target's body in degrees (`body_yaw`), which picks the map its shooter sees; None for the front
    # map on its own axes.
    facing: Any = None
    # The penetration curves of each weapon row (the fields of a `bullet_pierce.PierceTable`); None: any wall stops
    # its round.
    pierce: Any = None


def body_yaw(state: MotorState) -> Any:
    """The yaw (degrees) a bot's body faces: its view, which a walk with no aim turns along the way, or the way it lies
    while prone."""
    if state.prone_yaw is None or state.stance is None:
        return state.yaw
    return jnp.where(state.stance == _PRONE, state.prone_yaw, state.yaw)


def hit_model(
    weapon: str,
    *,
    theater: str = "tug",
    stance: str = "stand",
    aim_group: str = "chest",
    armour: str = "none",
    weapons: Sequence[str] | None = None,
    armours: Sequence[str] | None = None,
) -> HitModel:
    """The `HitModel` of `weapon` against a target in `stance` that wears `armour`, aimed at the middle of
    `aim_group`, from the committed hit-group map and theater values. With `weapons` and `armours` the model holds
    a row for each, for an episode to pick one of each (`HitModel.shooter`, `HitModel.armour`)."""
    from mapgen.sim import armour as armour_values  # noqa: PLC0415
    from mapgen.sim import bullet_damage, bullet_hits  # noqa: PLC0415

    hit_map = bullet_hits.committed_map(theater)
    table = bullet_hits.damage_table([weapon] if weapons is None else list(weapons), theater)
    return HitModel(
        jnp.asarray(hit_map.cells),
        hit_map.left,
        hit_map.bottom,
        hit_map.step,
        jnp.asarray(table.distances, jnp.float32),
        jnp.asarray(table.damages, jnp.float32),
        jnp.asarray(table.factors, jnp.float32),
        jnp.int32(bullet_hits.STANCES.index(stance)),
        jnp.float32(hit_map.middle(stance, aim_group)),
        jnp.asarray([armour_values.group_factor(armour, g) for g in bullet_damage.HIT_GROUPS], jnp.float32),
        max_ranges=jnp.asarray(table.max_ranges, jnp.float32),
        armours=None
        if armours is None
        else jnp.asarray(
            [[armour_values.group_factor(a, g) for g in bullet_damage.HIT_GROUPS] for a in armours], jnp.float32
        ),
        side_aim=jnp.asarray(hit_map.aim_point(stance, aim_group, "side"), jnp.float32),
    )


@cache
def plain_shape() -> HitModel:
    """The body that the rounds of a bot meet when no hit model is asked for: a standing player with no armour."""
    with jax.ensure_compile_time_eval():
        return hit_model("weapon_m4a1")


def landing_damage(
    model: HitModel, yaw_offset: Any, pitch_offset: Any, distance: Any, bearing: Any = None
) -> jax.Array:
    """The hit group and damage (2 floats) of a round that lands `yaw_offset` and `pitch_offset` degrees off the
    bot's aim point on a target `distance` away: the group of the map cell, and the health lost in the target's
    armour. `bearing` is the yaw (degrees) from the shooter to the target; with the model's `facing` it picks the
    view of the target that the shooter has. Without them the round reads the front map."""
    from mapgen.sim import bullet_hits  # noqa: PLC0415

    shooter = jnp.int32(0) if model.shooter is None else model.shooter
    armour = model.armour
    if model.armour_acts is not None:
        armour = jnp.where(model.armour_acts[shooter], armour, 1.0)
    yaw_error = jnp.radians(jnp.asarray(yaw_offset, jnp.float32))
    distance = jnp.asarray(distance, jnp.float32)
    aim_height, seen_from = model.aim_height, None
    if bearing is not None and model.facing is not None:
        seen_from = jnp.radians(jnp.asarray(bearing + 180.0 - model.facing, jnp.float32))
        view, sign = bullet_hits.seen_view(seen_from, jnp)
        aim_height = jnp.where(view == 1, model.side_aim[1], aim_height)
        yaw_error = yaw_error + jnp.where(view == 1, jnp.arctan2(sign * model.side_aim[0], distance), 0.0)
        seen_from = seen_from[None]
    group, lost = bullet_hits.jax_round_damage(
        model.cells,
        left=model.left,
        bottom=model.bottom,
        step=model.step,
        distances=model.distances,
        damages=model.damages,
        factors=model.factors,
        shooter=shooter[None],
        stance=model.stance[None],
        distance=distance[None],
        aim_height=aim_height[None],
        yaw_error=yaw_error[None],
        pitch_error=jnp.radians(jnp.asarray(pitch_offset, jnp.float32))[None],
        damage_factor=None if model.damage_factor is None else model.damage_factor[None],
        armour=armour[None],
        max_ranges=model.max_ranges,
        seen_from=seen_from,
    )
    return jnp.stack([group[0].astype(jnp.float32), lost[0]])


def pellet_sum(each: Any, mask: Any) -> jax.Array:
    """The hit group and damage (2 floats) of a round of pellets from `each` (P x 2: the `landing_damage` of every
    pellet slot) and `mask` (P: the slots fired): the damage is the sum over fired pellets, and the group is the
    first fired pellet that hit one (`bullet_hits.MISS` as a float when none did)."""
    landed = mask & (each[:, 0] >= 0)
    first = jnp.argmax(landed)
    group = jnp.where(jnp.any(landed), each[first, 0], jnp.float32(-1.0))
    return jnp.stack([group, jnp.sum(jnp.where(mask, each[:, 1], 0.0))]).astype(jnp.float32)


@partial(jax.tree_util.register_dataclass, data_fields=["turn"], meta_fields=["round", "pellet"])
@dataclass(frozen=True)
class RoundTurns:
    """The pellets that a gun may fire in one step: one entry for each pellet of each round (S)."""

    turn: Any  # S x 2: the yaw and pitch, in degrees, that the pellet leaves off the view
    round: tuple[int, ...]  # S: which round of the step it belongs to, from 0
    pellet: tuple[int, ...]  # S: its number in that round, from 0


def _pellets_fired(turns: RoundTurns, hits: HitModel | None) -> jax.Array:
    """Which pellets each round of the step fires (R x S): all of its entries in `turns` that the weapon of `hits` has
    pellets for (one without pellets)."""
    rounds = np.arange(max(turns.round) + 1)[:, None] == np.asarray(turns.round)
    if hits is None or hits.pellet_mask is None:
        return jnp.asarray(rounds & (np.asarray(turns.pellet) == 0))
    return jnp.asarray(rounds) & hits.pellet_mask[np.asarray(turns.pellet)]


# Half the side of the box the engine sweeps along the view for a melee swing, from the eye to the weapon's reach:
# mins -4 and maxs 4 in `CINSWeapon::TestMeleeSwingCollision` of `server_srv.so` (sha256 5d7fa5415321...).
MELEE_BOX_HALF: Final = 4.0
# Half the height of a standing player's hull.
_HULL_HALF_HEIGHT: Final = 36.0


# How far past the weapon's range the feet of a target may be for a swing to hit, units. Measured with the kabar (range
# 75) and the view on the chest: hits at 75 and 80, none at 82. The game's swing meets the hit boxes, not the hull.
MELEE_PAST_RANGE: Final = 6.0


def is_behind(at: Any, yaw: Any, target_at: Any, target_yaw: Any) -> jax.Array:
    """Whether a swing of a player at `at` that looks along `yaw` counts as from behind its target
    (`CINSPlayer::IsBehindAndFacingTarget`): the target looks away, the player looks within 60 degrees of it, and the
    two look roughly the same way."""
    way = (jnp.asarray(target_at) - jnp.asarray(at))[:2]
    way = way / jnp.maximum(jnp.linalg.norm(way), 1e-6)

    def ahead(degrees: Any) -> jax.Array:
        turn = jnp.radians(degrees)
        return jnp.stack([jnp.cos(turn), jnp.sin(turn)])

    mine, theirs = ahead(yaw), ahead(target_yaw)
    result: jax.Array = (way @ theirs > 0.0) & (way @ mine > 0.5) & (theirs @ mine > -0.3)
    return result


def _beside(off: Any, yaw: Any, distance: Any) -> jax.Array:
    """How far (3) the view passes a target that lies at `yaw` and `distance`, when it is `off` (the yaw and pitch, in
    degrees) from it."""
    left, up = distance * jnp.tan(jnp.radians(jnp.clip(off, -60.0, 60.0)))
    side = jnp.radians(yaw)
    return jnp.stack([-jnp.sin(side) * left, jnp.cos(side) * left, up])


# How far to each side of the view a knife sweeps, degrees: the theater's swings go from east to west, and
# `CINSWeaponMeleeBase::DoSwing` plays that as 45 degrees on one side to 45 on the other. Measured: hits at 30 degrees.
MELEE_HALF_ARC: Final = 45.0


def melee_hits(yaw_offset: Any, pitch_offset: Any, distance: Any, reach: Any) -> jax.Array:
    """Whether a swing whose view is `yaw_offset` and `pitch_offset` degrees off a target `distance`
    away touches it: the target is within `reach` plus the measured `MELEE_PAST_RANGE`, and within the arc
    of the swing. The half widths of the swept box and of the target's hull widen the arc by the angle they subtend at
    `distance`."""
    width = BODY_RADIUS + MELEE_BOX_HALF
    in_range = distance <= reach + MELEE_PAST_RANGE
    across = jnp.abs(yaw_offset) <= MELEE_HALF_ARC + jnp.degrees(jnp.arctan2(width, distance))
    up = jnp.abs(pitch_offset) <= jnp.degrees(jnp.arctan2(_HULL_HALF_HEIGHT + MELEE_BOX_HALF, distance))
    result: jax.Array = in_range & across & up
    return result


# How near the eye is to a stance's height, units, when the change to that stance is over.
EYE_ARRIVED: Final = 0.01


def crouched_eye(sights: Any) -> Any:
    """The eye height of a crouched bot whose sights are up by `sights` (0 to 1)."""
    return CROUCH_EYE_HEIGHT + (SIGHTED_CROUCH_EYE_HEIGHT - CROUCH_EYE_HEIGHT) * sights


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


def standing_on_ladder(intent: IntentArrays, climbing: Any) -> IntentArrays:
    """`intent` as it works on a ladder: a player there who presses crouch keeps the standing eye, stance and speed.
    The crouch works from the step after the ladder, if the player still holds it."""
    return intent._replace(crouch=intent.crouch & ~jnp.asarray(climbing, jnp.bool_))


def lean_shot_offset(lean: Any, crouched: Any) -> jax.Array:
    """Where the shot starts against an upright player of the same stance, (y to the left, z up) in units, for a
    lean of `lean` (-1 full left to 1 full right)."""
    stance = jnp.where(crouched, 1, 0)
    left = jnp.asarray(LEAN_SHOT_LEFT, jnp.float32)[stance]
    right = jnp.asarray(LEAN_SHOT_RIGHT, jnp.float32)[stance]
    result: jax.Array = jnp.where(lean < 0, -lean * left, lean * right)
    return result


def lean_head_offset(lean: Any, crouched: Any) -> jax.Array:
    """How far the head moves to the left (units) against an upright player of the same stance for a lean of
    `lean` (-1 full left to 1 full right)."""
    stance = jnp.where(crouched, 1, 0)
    left = jnp.asarray(LEAN_HEAD_LEFT, jnp.float32)[stance]
    right = jnp.asarray(LEAN_HEAD_RIGHT, jnp.float32)[stance]
    result: jax.Array = jnp.where(lean < 0, -lean * left, lean * right)
    return result


def to_world(yaw: Any, offset: Any) -> jax.Array:
    """A (y to the left, z up) offset of a player facing `yaw` (degrees) as a world vector."""
    rad = jnp.radians(yaw)
    left = jnp.stack([-jnp.sin(rad), jnp.cos(rad), jnp.zeros_like(rad)])
    offset = jnp.asarray(offset, jnp.float32)
    if offset.ndim == 0:
        scaled: jax.Array = left * offset
        return scaled
    result: jax.Array = left * offset[0] + jnp.array([0.0, 0.0, 1.0], jnp.float32) * offset[1]
    return result


def next_lean(lean: Any, asked: Any, dt: Any, *, crouched: Any = False, moving: Any = False) -> jax.Array:
    """The lean after a step of `dt` seconds toward `asked` (-1, 0 or 1; None for 0) at `LEAN_SPEED`. A bot that is
    `moving` leans only a share of the way."""
    goal = jnp.float32(0.0) if asked is None else jnp.asarray(asked, jnp.float32)
    stance = jnp.where(crouched, 1, 0)
    left = jnp.asarray(LEAN_MOVING_LEFT, jnp.float32)[stance]
    right = jnp.asarray(LEAN_MOVING_RIGHT, jnp.float32)[stance]
    goal = jnp.where(moving, goal * jnp.where(goal < 0, left, right), goal)
    step = LEAN_SPEED * dt
    result: jax.Array = jnp.clip(lean + jnp.clip(goal - lean, -step, step), -1.0, 1.0).astype(jnp.float32)
    return result


def has_reacted(now: Any, aim_since: Any, reaction_time: Any) -> Any:
    """Whether a bot has had its reaction time at `now` on the target that it has aimed at since `aim_since`. Before
    that its view does not turn to the target, and none of its rounds is meant for it."""
    return now >= aim_since + reaction_time - SLACK


def view_owned(intent: IntentArrays, present: Any) -> Any:
    """Whether one bot owns its view: it has an aim target (`present` says which agents are there) or a view change it
    ordered. Only such a bot walks by its view, and gets on a ladder by it. The motor turns the view of any other bot
    toward its way, so that bot counts as one that looks where it goes, also while it still turns."""
    owned = (intent.aim_at >= 0) & present[jnp.maximum(intent.aim_at, 0)]
    owned = owned | intent.has_aim_point | (intent.primitive == PEEK) | (intent.primitive == STRAFE_SHOOT)
    return owned | (intent.view_change is not None)


def slide_seconds(seconds: Any) -> Any:
    """How long a slide lasts for the kit's `weightmotion.SLIDE_SECONDS`."""
    return SLIDE_SECONDS + seconds - SLIDE_THEATER_SECONDS


def slide_curve(state: MotorState) -> tuple[Any, Any]:
    """The `weightmotion.SLIDE_SPEED` and `SLIDE_SECONDS` of the bot's kit, or those of the measured slide."""
    if state.walk is None:
        return SLIDE_THEATER_SPEED, SLIDE_THEATER_SECONDS
    # One bot's curves, or those of many (bots x curves).
    return state.motion[..., 3], state.motion[..., 4]


def still_slides(state: MotorState, now: Any) -> Any:
    """Whether the slide that the bot began last goes on."""
    return jnp.isfinite(state.slide_since) & (now - state.slide_since < slide_seconds(slide_curve(state)[1]) - SLACK)


def slide_distance(
    elapsed: Any,
    speed: Any = SLIDE_THEATER_SPEED,
    seconds: Any = SLIDE_THEATER_SECONDS,
    values: settings.PlayValues = settings.GAME_VALUES,
) -> jax.Array:
    """The distance in units a slide has covered `elapsed` seconds after the press (it holds after the end), with the
    kit's `weightmotion.SLIDE_SPEED` and `SLIDE_SECONDS`."""
    fast_speed, end_speed, end_seconds = slide_course(values)
    length = slide_seconds(seconds)
    t = jnp.clip(elapsed, 0.0, length)
    fast = jnp.minimum(t, length - end_seconds)
    result: jax.Array = speed / SLIDE_THEATER_SPEED * (fast_speed * fast + end_speed * (t - fast))
    return result


def crouch_paced(velocity: Any) -> Any:
    """The velocity (... x 2) of a player whose slide is over: at most the speed of a crouched one, in the air too."""
    speed = jnp.linalg.norm(velocity, axis=-1, keepdims=True)
    return (velocity * jnp.minimum(1.0, MAX_CROUCH_SPEED / jnp.maximum(speed, 1e-6))).astype(jnp.float32)


def slide_met(  # noqa: PLR0917
    state: MotorState,
    start: Any,
    wanted: Any,
    reached: Any,
    now: Any,
    dt: Any,
    falls: Any,
    struck: Any,
    values: settings.PlayValues = settings.GAME_VALUES,
) -> MotorState:
    """One bot after the step that began at `now`, in which the world let it get from `start` to `reached` on its way
    to `wanted`: its slide is over where the game ends it, and it goes on crouched.

    `CINSPlayer::SlidePostThink` ends a slide that is off the ground (`falls`), comes uphill (`IsSlideUpHill`) or hardly
    moves, and `CINSGameMovement::HandleCustomCollision` one that runs into something. The world takes the part of a
    move out that leads into what is in its way, so that part is the cosine that the game compares. A breakable that
    the slide `struck` is gone, and the slide goes on."""
    asked, made = (wanted - start)[:2], reached - start
    length, run = jnp.linalg.norm(asked), jnp.linalg.norm(made[:2])
    lost = jnp.linalg.norm(asked - made[:2])
    met = (length > SLIDE_IMPACT_SPEED * dt) & (lost >= values.slide_probe_dot * length)
    still = jnp.linalg.norm(made) < values.slide_impact_epsilon * dt / values.slide_sample_period
    rises = made[2] > SLIDE_MAX_RISE * run + SLACK
    # A slide whose time runs out in this step ends by itself.
    goes_on = still_slides(state, now) & still_slides(state, now + dt)
    ends = goes_on & (((met | still) & ~struck) | rises | falls)
    walk = state.walk
    if walk is not None:
        walk = walk._replace(velocity=jnp.where(ends, crouch_paced(walk.velocity), walk.velocity))
    return state._replace(slide_since=jnp.where(ends, jnp.nan, state.slide_since).astype(jnp.float32), walk=walk)


def motor_state(position: Any, yaw: Any = 0.0, pitch: Any = 0.0, knobs: Level0Knobs = DEFAULT_KNOBS) -> MotorState:
    """A bot standing at `position` looking along `yaw` and `pitch` (degrees), with no aim target, that
    reacts and aims by `knobs`."""
    pos = jnp.asarray(position, jnp.float32)
    zero3 = jnp.zeros(3, jnp.float32)
    return MotorState(
        position=pos,
        yaw=jnp.float32(yaw),
        pitch=jnp.float32(pitch),
        aim_kind=jnp.int32(AIM_NONE),
        aim_id=jnp.int32(-1),
        aim_point=zero3,
        aim_since=jnp.float32(0.0),
        error=jnp.zeros(2, jnp.float32),
        known_id=jnp.int32(-1),
        known_since=jnp.float32(0.0),
        known_at=jnp.float32(0.0),
        known_error=jnp.zeros(2, jnp.float32),
        primitive=jnp.int32(NO_PRIMITIVE),
        primitive_point=zero3,
        primitive_side=jnp.int32(1),
        primitive_since=jnp.float32(0.0),
        primitive_hold=jnp.float32(PEEK_HOLD),
        origin=pos,
        fired=jnp.bool_(False),
        track_times=jnp.full(TRACK_HISTORY, jnp.nan, jnp.float32),
        track_points=jnp.zeros((TRACK_HISTORY, 3), jnp.float32),
        reaction_time=jnp.float32(knobs.reaction_time),
        aim_spread=jnp.float32(knobs.aim_spread),
        tracking_lag=jnp.float32(knobs.tracking_lag),
        turn_rate=jnp.float32(knobs.turn_rate),
        sprint_time=jnp.float32(0.0),
        heading=jnp.stack([jnp.cos(jnp.radians(jnp.float32(yaw))), jnp.sin(jnp.radians(jnp.float32(yaw)))]),
        slide_since=jnp.float32(jnp.nan),
        slide_origin=pos,
    )


def gait_limit(ordered: Any, crouched: Any, prone: Any = False) -> jax.Array:
    """The game's top speed for a bot that orders the speed `ordered`: the speed of the slowest gait of its stance
    that reaches it. No order (NaN) means the run gait."""
    standing = jnp.where(ordered <= WALK_SPEED, WALK_SPEED, jnp.where(ordered > SPRINT_ABOVE, MAX_SPEED, RUN_SPEED))
    low = jnp.where(ordered <= CROUCH_WALK_SPEED, CROUCH_WALK_SPEED, MAX_CROUCH_SPEED)
    return jnp.where(prone, PRONE_SPEED, jnp.where(crouched, low, standing))


def sighted_speed(speed: Any, crouched: Any, prone: Any = False) -> Any:
    """The speed of a bot with its sights up that would go at `speed` without them: they lower the top speed of its
    gait, and a slower order stays as it is."""
    return jnp.minimum(speed, speedfactors.SIGHTS_FACTOR * gait_limit(speed, crouched, prone))


def _sights_up(
    state: MotorState, intent: IntentArrays, now: Any, *, ready: Any, sprints: Any, changing: Any, grace: Any
) -> Any:
    """Whether a bot's sights are up or on their way up in this step (`CINSWeapon::ShouldBeInIronsight`). It holds the
    aim button (`IntentArrays.sights`) and nothing forces them down: a sprint, a slide, a change into or out of prone
    (`changing`), a longer crawl, or a weapon that is not `ready` for them (it has none, or is reloaded, drawn or put
    away). A jump, a change between standing and a crouch, a lean and a wall ahead leave them up. They come up again by
    themselves while the button is held."""
    asked = jnp.bool_(False) if intent.sights is None else jnp.asarray(intent.sights, jnp.bool_)
    slides = still_slides(state, now)
    crawls = jnp.bool_(False) if state.crawl_time is None else state.crawl_time > grace + SLACK
    return asked & jnp.asarray(ready, jnp.bool_) & ~sprints & ~slides & ~changing & ~crawls


def prone_change_limit(ordered: Any, stances: tuple[Any, Any], elapsed: Any, seconds: Any, dt: Any) -> jax.Array:
    """The mean top speed over the next `dt` seconds of a change into or out of prone that began `elapsed` seconds ago
    and takes `seconds`, for a bot that orders the speed `ordered`. `stances` are the old and the new one.

    The game changes one stance at a time, so a change between standing and prone goes through a crouch. In each part
    the top speed drops (or rises) to the one of the new stance at once and moves back toward the one of the old
    stance by the fourth power of the time gone (`CINSGameMovement::CheckParameters`), until the part ends."""
    stance_from, stance = stances
    # A bot out of a sprint starts from the run speed.
    order = jnp.minimum(ordered, RUN_SPEED)
    low = gait_limit(order, True)
    old = gait_limit(order, stance_from == _CROUCH, stance_from == _PRONE)
    new = gait_limit(order, stance == _CROUCH, stance == _PRONE)
    into = jnp.where(stance_from == _CROUCH, 0.0, CROUCH_SECONDS)
    first = jnp.where(stance == _PRONE, into, PRONE_TO_CROUCH_SECONDS)

    def part(before: Any, after: Any, length: Any, start: Any) -> Any:
        a, b = jnp.clip(start, 0.0, length), jnp.clip(start + dt, 0.0, length)
        back = (b**5 - a**5) / (5.0 * jnp.maximum(length, SLACK) ** 4)
        return after * (b - a) + (before - after) * back

    way = part(old, low, first, elapsed) + part(low, new, seconds - first, elapsed - first)
    return ((way + new * jnp.clip(elapsed + dt - seconds, 0.0, dt)) / dt).astype(jnp.float32)


def with_stamina(state: MotorState, weight: Any) -> MotorState:
    """`state` (of one bot or many) with a full stamina bar for a bot that carries `weight` (one, or one for each on
    the last axis). Its sprint then drains the bar. An empty bar neither ends nor slows a sprint: the game's
    `CanSprint` does not read it."""
    full = jnp.broadcast_to(jnp.asarray(stamina.stamina_max(weight), jnp.float32), jnp.shape(state.yaw))
    return state._replace(stamina=full, stamina_max=full)


def stamina_spent(state: MotorState) -> Any:
    """The share of its stamina bar that the bot has used (0 without a bar)."""
    return 0.0 if state.stamina is None else stamina.spent(state.stamina, state.stamina_max)


def limit_speed(requested: Any, crouched: Any, prone: Any = False) -> jax.Array:
    """The speed a bot can go: the request cut to the game's speed for its stance, never below 0."""
    cap = jnp.where(prone, PRONE_SPEED, jnp.where(crouched, MAX_CROUCH_SPEED, MAX_SPEED))
    default = jnp.where(prone, PRONE_SPEED, jnp.where(crouched, MAX_CROUCH_SPEED, RUN_SPEED))
    return jnp.where(jnp.isnan(requested), default, jnp.minimum(jnp.maximum(requested, 0.0), cap))


def view_fractions(step: Any, yaw: Any) -> jax.Array:
    """The ground vector `step` (2) of a bot that looks along `yaw` (degrees), with the game's side and back
    fractions: its part along the view is kept when it points forward and scaled by `BACK_MOVE_FRACTION` when it
    points back, and its part across the view is scaled by `SIDE_MOVE_FRACTION`. Each axis has its own fraction, so a
    diagonal bends toward the view's axis."""
    rad = jnp.radians(yaw)
    forward = jnp.stack([jnp.cos(rad), jnp.sin(rad)])
    right = jnp.stack([jnp.sin(rad), -jnp.cos(rad)])
    along = jnp.dot(step, forward)
    across = jnp.dot(step, right)
    along = jnp.where(along < 0.0, along * BACK_MOVE_FRACTION, along)
    return forward * along + right * (across * SIDE_MOVE_FRACTION)


def view_relative_step(pos: Any, new: Any, yaw: Any) -> jax.Array:
    """The point a walk from `pos` to `new` reaches when the bot looks along `yaw` (degrees): the step, which has been
    cut to the stance's top speed already, with `view_fractions`. The height of the step stays as it is."""
    return jnp.concatenate([pos[:2] + view_fractions(new[:2] - pos[:2], yaw), new[2:]])


def body_stance(state: MotorState, crouched: Any) -> jax.Array:
    """The stance of a bot's body (an index into `STANCES`) after a step: the motor's, which refuses some changes, or by
    `crouched` for a bot with no stance state."""
    stance: jax.Array = jnp.where(crouched, _CROUCH, 0) if state.stance is None else state.stance
    return stance.astype(jnp.int32)


def holds_forward(way: Any, yaw: Any) -> jax.Array:
    """Whether a bot that looks along `yaw` (degrees) and moves along `way` (its first two parts are read) holds the
    forward key (`FORWARD_KEY_SHARE`)."""
    rad = jnp.radians(yaw)
    along = way[0] * jnp.cos(rad) + way[1] * jnp.sin(rad)
    result: jax.Array = along > FORWARD_KEY_SHARE * jnp.linalg.norm(way[:2])
    return result


def look_at(origin: Any, target: Any) -> tuple[jax.Array, jax.Array]:
    """The yaw and pitch, in degrees, from `origin` to `target`."""
    d = target - origin
    return jnp.degrees(jnp.arctan2(d[1], d[0])), jnp.degrees(jnp.arctan2(d[2], jnp.hypot(d[0], d[1])))


def _wrap(angle: jax.Array) -> jax.Array:
    return (angle + 180.0) % 360.0 - 180.0


# The game clamps the view pitch to this many degrees up or down.
MAX_VIEW_PITCH: Final = 89.0
# How far the view turns with the bipod down (degrees): each way from the yaw at the deploy, and the lowest and the
# highest pitch (up is negative). The theater's values. The rule is a static read of the client library (`client.so`,
# 0x2f3370, a virtual function of the weapon that changes the user command): the view stops at a limit and the bipod
# stays down. The server does not check them.
_BIPOD_TEMPLATE: Final = theater_reads.load()["bipod"]["template"]
BIPOD_YAW_LIMIT: Final = float(_BIPOD_TEMPLATE["bipod_yaw_limit"]["value"])
BIPOD_PITCH_LIMITS: Final = (
    float(_BIPOD_TEMPLATE["bipod_pitch_min"]["value"]),
    float(_BIPOD_TEMPLATE["bipod_pitch_max"]["value"]),
)


# The eye moves to its height over the bipod in at most this long (`CINSGameMovement::SetWeaponEyeOffset`), units a
# second for the longest way, from the standing to the crouched eye.
BIPOD_EYE_SECONDS: Final = 0.25
BIPOD_EYE_SPEED: Final = (STAND_EYE_HEIGHT - CROUCH_EYE_HEIGHT) / BIPOD_EYE_SECONDS


def low_stance(motor: MotorState) -> jax.Array:
    """Whether a bot with an eye state is low: its eye is below halfway between the standing and the crouched eye. A
    bipod that is down moves the eye and not the body, so then its stance says it."""
    low = motor.eye < jnp.float32((STAND_EYE_HEIGHT + CROUCH_EYE_HEIGHT) / 2)
    if motor.bipod_stance is None:
        return jnp.asarray(low)
    return jnp.where(motor.bipod_stance >= 0, motor.bipod_stance != 0, low)


def clamp_view(yaw: Any, pitch: Any) -> tuple[jax.Array, jax.Array]:
    """The view as the game keeps it: yaw wrapped to [-180, 180) and pitch clamped to +-`MAX_VIEW_PITCH`."""
    return _wrap(jnp.asarray(yaw)), jnp.clip(jnp.asarray(pitch), -MAX_VIEW_PITCH, MAX_VIEW_PITCH)


def bipod_view(yaw: Any, pitch: Any, deploy_yaw: Any) -> tuple[jax.Array, jax.Array]:
    """The view with the bipod down: the yaw stays within `BIPOD_YAW_LIMIT` of the yaw of the deploy, and the pitch
    within `BIPOD_PITCH_LIMITS` of level. The view stops at a limit, and the bipod stays down."""
    turned = jnp.clip(_wrap(yaw - deploy_yaw), -BIPOD_YAW_LIMIT, BIPOD_YAW_LIMIT)
    return _wrap(deploy_yaw + turned), jnp.clip(pitch, *BIPOD_PITCH_LIMITS)


def lagged_point(times: Any, points: Any, when: Any) -> jax.Array:
    """The position at time `when` from samples newest first (`times` NaN where empty), as
    `mapgen.sim.kinematics.lagged_point`: interpolated between the samples around `when`, the newest if
    `when` is not before it, the oldest if `when` is before every sample."""
    filled = jnp.isfinite(times)
    reached = filled & (times <= when + SLACK)
    found = jnp.any(reached)
    i = jnp.where(found, jnp.argmax(reached), jnp.maximum(filled.sum() - 1, 0))
    newer = jnp.maximum(i - 1, 0)
    span = times[newer] - times[i]
    interpolate = found & (i > 0) & (span > 0.0)
    w = jnp.where(interpolate, jnp.clip((when - times[i]) / jnp.where(interpolate, span, 1.0), 0.0, 1.0), 0.0)
    result: jax.Array = points[i] + (points[newer] - points[i]) * w
    return result


def _toward(a: jax.Array, b: jax.Array, distance: jax.Array) -> jax.Array:
    """The point `distance` from `a` toward `b`, or `b` if it is closer."""
    d = jnp.sqrt(((b - a) ** 2).sum())
    near = (d <= distance) | (d == 0.0)
    result: jax.Array = jnp.where(near, b, a + (b - a) * (distance / jnp.where(near, 1.0, d)))
    return result


def _primitive_position(  # noqa: PLR0917
    kind: Any, point: Any, side: Any, origin: Any, speed: Any, t: Any, yaw_to_point: Any, hold: Any = PEEK_HOLD
) -> jax.Array:
    ox, oy, oz = origin[0], origin[1], origin[2]
    start = jnp.arctan2(oy - point[1], ox - point[0])
    sweep = math.radians(PIE_SWEEP) * side
    fraction = jnp.clip(speed * t / (CORNER_RADIUS * jnp.abs(sweep)), -1.0, 1.0)
    angle = start + fraction * sweep
    pie = jnp.stack([point[0] + CORNER_RADIUS * jnp.cos(angle), point[1] + CORNER_RADIUS * jnp.sin(angle), oz])
    radians = jnp.radians(yaw_to_point)
    right = jnp.stack([jnp.sin(radians), -jnp.cos(radians)])
    out = PEEK_OFFSET / jnp.maximum(speed, 1e-9)
    peek = jnp.where(
        t < out,
        speed * t,
        jnp.where(t < out + hold, PEEK_OFFSET, jnp.maximum(0.0, PEEK_OFFSET - speed * (t - out - hold))),
    )
    width = speed * STRAFE_SPEED_FACTOR * STRAFE_PERIOD
    phase = (t / STRAFE_PERIOD) % 2.0
    strafe = width * jnp.where(phase <= 1.0, phase, 2.0 - phase)
    offset = side * jnp.where(kind == PEEK, peek, strafe)
    sideways = jnp.stack([ox + right[0] * offset, oy + right[1] * offset, oz])
    result: jax.Array = jnp.where(kind == PIE_CORNER, pie, sideways)
    return result


def primitive_seconds(kind: Any, speed: Any, hold: Any) -> Any:
    """How long a primitive at `speed` keeps the bot at work: a pie corner to the end of its sweep, a peek to the end
    of its hold (`_primitive_position`), before the way back."""
    speed = jnp.maximum(speed, 1e-9)
    sweep = CORNER_RADIUS * math.radians(PIE_SWEEP) / speed
    return jnp.where(kind == PIE_CORNER, sweep, PEEK_OFFSET / speed + hold)


def hit_box_offset(yaw_error: Any, pitch_error: Any, distance: Any) -> Any:
    """How far a shot line is from the centre of a target's hit box, in hit box sizes: the angle between the line
    and the line to the target's aim point (yaw and pitch errors in degrees), divided by the angle that a hit box
    of `BODY_RADIUS` subtends at `distance`. A measure of the aim for rewards and tests (at most 1 is on target): what a
    round hits is up to the silhouette (`landing_damage`)."""
    size = jnp.degrees(jnp.arctan2(BODY_RADIUS, distance))
    return jnp.hypot(yaw_error, pitch_error) / size


def aim_spread_at(spread: Any, distance: Any) -> Any:
    """`mapgen.sim.limits.aim_spread_at` on arrays: the sideways aim error's scale at `distance`."""
    if settings.HUMAN_AIM:
        offset = AIM_OFFSET_UNITS / settings.MEASURED_AIM_SPREAD * spread
        sideways = jnp.hypot(distance * jnp.tan(jnp.radians(spread)), offset)
        return jnp.degrees(jnp.arctan2(sideways, distance))
    offset = AIM_NEAR_RANGE * jnp.tan(jnp.radians(spread))
    return jnp.minimum(spread, jnp.maximum(AIM_FLOOR_DEG, jnp.degrees(jnp.arctan2(offset, distance))))


def aim_pitch_at(spread: Any, distance: Any) -> Any:
    """`mapgen.sim.limits.aim_pitch_at` on arrays: the vertical aim error's scale at `distance`."""
    if settings.HUMAN_AIM:
        vertical = distance * jnp.tan(jnp.radians(AIM_VERTICAL_RATIO * spread))
        offset = AIM_VERTICAL_OFFSET_UNITS / settings.MEASURED_AIM_SPREAD * spread
        return jnp.degrees(jnp.arctan2(jnp.hypot(vertical, offset), distance))
    return aim_spread_at(spread, distance)


# The random stream of the time at which a bot corrects its aim.
CORRECTION_STREAM: Final = 0xA1


def aim_corrected(key: jax.Array, dt: Any, distance: Any) -> jax.Array:
    """`mapgen.sim.limits.aim_corrected` for one step of `dt` seconds: whether the bot draws its next aim error now."""
    if not settings.HUMAN_AIM:
        return jnp.bool_(False)
    # `jnp.interp` finds the segment with a loop, which costs the GPU a host copy per pass. The sum of what each
    # segment adds up to `distance` is the same value.
    ends, seconds = np.array(AIM_HOLD_DISTANCES), np.array(AIM_HOLD_SECONDS)
    lengths = np.diff(ends)
    along = jnp.clip((distance - ends[:-1]) / lengths, 0.0, 1.0)
    hold = seconds[0] + jnp.sum(along * np.diff(seconds))
    drawn: jax.Array = jax.random.uniform(jax.random.fold_in(key, CORRECTION_STREAM)) < -jnp.expm1(-dt / hold)
    return drawn


def aim_noise(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """Standard aim draws: normal, or with the measured aim (`settings.HUMAN_AIM`) Student-t with
    `AIM_TAIL_DF` degrees of freedom, so that scaling them by `aim_spread_at` and `aim_pitch_at` gives the error."""
    if settings.HUMAN_AIM:
        # Bailey's polar form. `jax.random.t` draws by rejection, and its loop costs the GPU a host copy per pass.
        u, v = jax.random.uniform(key, (2, *shape), minval=jnp.finfo(jnp.float32).tiny)
        radius = jnp.sqrt(AIM_TAIL_DF * jnp.expm1(-2.0 / AIM_TAIL_DF * jnp.log(u)))
        # The barrier keeps the compiler from merging the last product into the sums around it, which would round
        # differently in each compiled loop.
        return jax.lax.optimization_barrier(radius * jnp.cos(2.0 * jnp.pi * v))
    return jax.random.normal(key, shape)


def aim_error(draws: Any, scale: Any, radians: bool = False) -> Any:
    """The aim error, `draws` (from `aim_noise`) times `scale` (degrees, or radians when `radians`); with the
    measured aim clipped to `AIM_MAX_ERROR_DEG` either way."""
    error = draws * scale
    if not settings.HUMAN_AIM:
        return error
    cap = math.radians(AIM_MAX_ERROR_DEG) if radians else AIM_MAX_ERROR_DEG
    return jnp.clip(error, -cap, cap)


def view_limit(
    stance: Any, moving: Any, sprinting: Any, turn_rate: Any, dt: float, *, lean: jax.Array | None = None
) -> jax.Array:
    """The most the view may turn in one tick of `dt` seconds, yaw and pitch in degrees: the smaller of the
    `turn_rate` knob and the theater's turn limit for the bot's state. `stance` indexes `STANCES`; a prone bot
    that `moving` crawls, and a standing bot that is `sprinting` sprints. `lean` is how far the bot leans: not 0 is the
    lean of the theater, in any stance but prone."""
    row = jnp.where((stance == _PRONE) & moving, _CRAWL_ROW, jnp.where((stance == 0) & sprinting, _SPRINT_ROW, stance))
    if lean is not None:
        row = jnp.where((stance != _PRONE) & ~jnp.asarray(sprinting) & (lean != 0.0), _LEAN_ROW, row)
    theater = jnp.asarray(TURN_LIMITS, jnp.float32)[row]
    result: jax.Array = jnp.minimum(turn_rate, theater) * dt
    return result


# The head of the game's own bots (`PlayerBody::Upkeep`). It starts to turn to a new enemy slowly and has its full speed
# after `HEAD_STARTS` seconds. Within the angle whose cosine is `HEAD_SLOWS`, about 46 degrees, it slows down, to
# `HEAD_SLOWEST` of its speed on the target; with its sights up it does not (`CINSBotBody::ShouldEaseAngularVelocity`).
# Up and down it is half as fast. The turn limits of the theater are for people: the function sets the view itself.
HEAD_STARTS: Final = 0.25
HEAD_SLOWS: Final = 0.7
HEAD_SLOWEST: Final = 0.02
HEAD_PITCH: Final = 0.5
SERVER_TICKS: Final = 64.0  # a second
HEAD_TICKS: Final = max(1, round(TICK * SERVER_TICKS))  # the server ticks in which a stock bot's head turns in a step


def bot_head_limit(rate: Any, turns_for: Any, view: Any, wanted: Any, sighted: Any) -> jax.Array:
    """How fast the head of a stock bot turns now, yaw and pitch in degrees a second. `rate` is its full speed,
    `turns_for` how long it has turned to this enemy, `view` and `wanted` (yaw and pitch in degrees) where it looks and
    where it wants to, `sighted` whether its sights are up."""
    (yaw, pitch), (to_yaw, to_pitch) = jnp.radians(jnp.asarray(view)), jnp.radians(jnp.asarray(wanted))
    near = jnp.cos(pitch) * jnp.cos(to_pitch) * jnp.cos(to_yaw - yaw) + jnp.sin(pitch) * jnp.sin(to_pitch)
    left = 1.0 - (1.0 - HEAD_SLOWEST) * jnp.clip((near - HEAD_SLOWS) / (1.0 - HEAD_SLOWS), 0.0, 1.0)
    slowed = jnp.where(sighted, 1.0, jnp.sin(jnp.pi / 2 * left))
    speed = rate * slowed * jnp.clip(turns_for / HEAD_STARTS, 0.0, 1.0)
    return jnp.stack([speed, HEAD_PITCH * speed])


def bot_head_turn(
    rate: Any, turns_for: Any, view: Any, wanted: Any, *, sighted: Any, dt: float, path: Any = None
) -> jax.Array:
    """How far the head of a stock bot turns in a step of `dt` seconds, yaw and pitch in degrees: server tick by server
    tick, because its speed changes on the way (`bot_head_limit`), and so does the point it turns to: that lies `path`
    (`IntentArrays.aim_path`) from `wanted`. The game turns every head at the start of a server tick, before its bot
    thinks (`NextBotManager::Update`), so the first turn comes one tick after the order."""
    ticks = max(1, round(dt * SERVER_TICKS))
    part, change = dt / ticks, jnp.zeros(2, jnp.float32)
    for i in range(ticks):
        now = view + change
        goal = wanted if path is None else wanted + path[i]
        most = bot_head_limit(rate, turns_for + (i + 1) * part, now, goal, sighted) * part
        left = goal - now
        change = change + jnp.clip(left.at[0].set(_wrap(left[0])), -most, most)
    return change


def prone_yaw_change(change: Any, offset: Any) -> jax.Array:
    """The part of the yaw `change` (degrees) that the view of a prone, still bot makes, when the view is `offset`
    degrees from the way its body points. The view stays within the theater's prone range of the body. Over the last
    part of the range each bit of a turn away from the body counts for less, down to `fraction` of it at the end. The
    game does this in each rendered frame, so this is the sum over many small turns."""
    amount, approach, fraction = PRONE_YAW_LIMIT
    side = jnp.where(change < 0.0, -1.0, 1.0)
    asked, start = jnp.abs(change), side * offset
    free = jnp.clip(amount - approach - start, 0.0, asked)
    past, loss = jnp.maximum(start + free - (amount - approach), 0.0), (1.0 - fraction) / approach
    slowed_part = (1.0 / loss - past) * (1.0 - jnp.exp(-loss * (asked - free)))
    end = jnp.clip(start + free + slowed_part, -amount, amount)
    result: jax.Array = (side * (end - start)).astype(jnp.float32)
    return result


def _next_bipod(
    stance: Any, intent: IntentArrays, ordered: Any, *, moves: Any, changing: Any, surface: Any
) -> jax.Array:
    """A bot's `MotorState.bipod_stance` after a step. `ordered`
    is the stance its intent asks for, `moves` whether it asks to move and `changing` whether it is on its way into
    or out of prone."""
    asked = jnp.bool_(False) if intent.bipod is None else jnp.asarray(intent.bipod, jnp.bool_)
    prone = ordered == _PRONE
    still = prone | ~moves
    kept = (stance == ordered) & still
    # A change into prone deploys with no trace; a bot that is getting up cannot deploy.
    fresh = still & (surface | (prone & changing)) & ~(changing & ~prone)
    down = asked & (kept | fresh)
    return jnp.where(down, ordered, -1).astype(jnp.int32)


def with_jump(motors: MotorState) -> MotorState:
    """`motors` with the state of a jump: every bot is on the ground and can jump."""
    shape = motors.yaw.shape
    return motors._replace(
        jump_ready_at=jnp.full(shape, NEVER, jnp.float32),
        jump_held=jnp.zeros(shape, jnp.bool_),
        airborne_jump=jnp.zeros(shape, jnp.bool_),
        landed_at=jnp.full(shape, NEVER, jnp.float32),
    )


def _asks_jump(intent: IntentArrays) -> jax.Array:
    return jnp.bool_(False) if intent.jump is None else jnp.asarray(intent.jump, jnp.bool_)


def _takes_off(state: MotorState, intent: IntentArrays, now: Any, *, on_ground: Any, blocked: Any) -> jax.Array:
    """Whether the bot jumps in this step (`mapgen.sim.jumping.take_off`). It has to stand at its full height before the
    step: a change of stance, in either direction, keeps it down."""
    upright, changing = jnp.bool_(True), jnp.bool_(False)
    if state.stance is not None:
        upright = state.stance == 0
    if state.stance_until is not None:
        changing = now < state.stance_until - SLACK
    if state.eye is not None:
        changing = changing | (state.eye < EYE_HEIGHT - SLACK)
    if state.bipod_stance is not None:
        blocked = blocked | (state.bipod_stance >= 0)
    # A throw keeps the bot on the ground, as it does the puppet.
    blocked = blocked | (intent.throw_kind >= 0)
    ground = jnp.asarray(on_ground, jnp.bool_) & ~state.airborne_jump
    result: jax.Array = jumping.take_off(
        _asks_jump(intent), state.jump_held, now, state.jump_ready_at, upright, changing, ground, blocked
    )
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
