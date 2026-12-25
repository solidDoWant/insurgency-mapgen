"""The stock-defender policy: a model of the game's stock Insurgent bots, as a pure JAX function.

In the engine the defenders of a calibration round are the stock bots, so calibration and the ranking
test play this policy for the defenders. The scripted and evolved defenders stay for training and the
exploit search. The policy has the shape of the other JAX policies (`mapgen.sim.jaxscripted`): a
function `(TeamObservations, state, params, key) -> (TeamOrders, state)` for one team in one round,
`jax.vmap`ped over rounds, with its tables built once per map before play.

The rules are those of the game's checkpoint action for its own bots (static reads of the server library,
`CINSBotActionCheckpoint` and the actions it starts). Per defender, the first that applies:

- combat: it knows an attacker, because it saw them, was hit by them, or a teammate told it. It fires bursts
  at the enemy of its fight (`_engage`), with an aim that is off at first and settles (`aim_offset`). When it lost
  them it fires at that place or walks to where it last knew them, and forgets them when it stands there and has seen
  nobody for `CHASE_AFTER` seconds, or after `FORGET` seconds without news.
- look: it walks to a place that caught its attention, and is done when it gets there: an enemy shot or footsteps
  it heard, where it lost an enemy, or where a teammate fell. It keeps up to `PLACES` such places, goes to the most
  important one first and to the nearest of equal ones (`_listed`). A bot on guard, or on its way there, ends that
  first.
- counterattack: it goes from hiding spot to hiding spot in the zone, `SPOT_WAIT` seconds each. At each pick it may
  instead go for the attacker nearest to the point: the chance grows from 0 at 20 s to 1 at 60 s, counted from its own
  first look at the counterattack. With attackers in the zone it goes to a random area of the zone.
- contested point: with attackers in the zone it goes to a random area of the zone. A bot on guard leaves within
  `LEAVE_GUARD` seconds.
- hold: a sharpshooter (`HOLDER`) with none of that to do goes to a hiding spot around the point, crouches there and
  stays. Only an enemy in sight, a new point or, now and then, attackers in the zone make it leave.
- guard: it stands still, and now and then guards a spawn point of its team for `GUARD_SECONDS`. `idle_draw` decides
  that for each `IDLE_SLOT` seconds, for about a third of them. It goes there by a way of its own, much longer than
  the shortest one (`mapgen.sim.botpath`).

A bot that sees no attacker sprints while its goal is far (`HURRY_OVER`, `HURRY_RETAKE`, `HURRY_CHASE`), and runs the
rest.

A bot knows an enemy from its own sight, a hit, a shot or footsteps (`_learn`). No bot tells another one: the library
has a report of an enemy to the team (`CINSBotChatter::ReportEnemies`), but gives it words only where the rules'
`IsCoOp` holds, which no mode of this game has, and `AddStatement` drops a report without words.

A bot that a flash stops does nothing until its time is over (`_stand_flashed`).

The stock bots follow the nav only: the policy is marked as a stock-bot policy
(`mapgen.sim.climbs.movement_of`), so its team walks the stock bots' graph, without the ladders and
surfaces the nav leaves out.

The capture cue reads the attackers' positions against the objective's nav areas (x-y rectangles): the
game announces a capture to the whole team, so it needs no sight. Every draw comes from the key.
"""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    botpath,
    bullet_hits,
    server_settings,
    silhouettes,
)
from mapgen.sim._jaxstock_aim import (
    _Aim,
    _aims_at_it,
    _alerted,
    _apart,
    _aroused,
    _between,
    _capturing,
    _cosine,
    _directions,  # noqa: F401
    _eye_over,
    _fire_rocket,
    _follow,  # noqa: F401
    _goes_to,
    _group_middles,  # noqa: F401
    _Head,  # noqa: F401
    _holder_class,
    _keeps_fire,
    _listed,
    _look_again,  # noqa: F401
    _pick,
    _Places,
    _Rocket,  # noqa: F401
    _rocket_times,  # noqa: F401
    _sounds,  # noqa: F401
    _turn_head,
    aim_error,
    aim_offset,
    aim_tolerance,
    arousal_factor,
    attack_stance,
    bearings,
    excite,  # noqa: F401
    first_shot_delay,
    idle_draw,
    no_facts,
    server_clock,
    steady_seconds,
)
from mapgen.sim._jaxstock_combat import (
    ADVANCE,
    FROM_COVER,
    INTO_COVER,
    NO_FIGHT,
    OVER,  # noqa: F401
    PLACE,
    SEARCH,  # noqa: F401
    _breaks,  # noqa: F401
    _chase_from,  # noqa: F401
    _dark_silhouette,  # noqa: F401
    _engage,
    _Engaged,  # noqa: F401
    _exchanges,  # noqa: F401
    _Fight,  # noqa: F401
    _fight,
    _firing_position,  # noqa: F401
    _flee,
    _hiding_spot,
    _idle_kill,
    _is_still,  # noqa: F401
    _killers_places,  # noqa: F401
    _Knowledge,  # noqa: F401
    _learn,
    _loaded,  # noqa: F401
    _Look,  # noqa: F401
    _look,
    _Lost,  # noqa: F401
    _may_suppress,  # noqa: F401
    _menace,  # noqa: F401
    _Moves,  # noqa: F401
    _path_turns,
    _Posture,
    _postures,
    _reachable,  # noqa: F401
    _scan,
    _scared,
    _stand_flashed,
    _still_since,
    _struck,  # noqa: F401
    _suppress,
    _take_cover,
    _throw,
    _throw_seconds,  # noqa: F401
    _Throws,
    _view_wall,  # noqa: F401
    _Walk,  # noqa: F401
    _walk,
    _way_off,
)
from mapgen.sim._jaxstock_tables import (
    _CROUCH,
    _DIFFICULTY_FACTORS,  # noqa: F401
    _DRAWS,
    _GAME_DEFAULTS,
    _LEVELS,  # noqa: F401
    _PRONE,  # noqa: F401
    _ROUTES,
    _SLACK,
    ACTION_TURN,
    AIM_FAR,  # noqa: F401
    AIMS_AT,  # noqa: F401
    AROUND_PLACES,  # noqa: F401
    AROUND_RADIUS,  # noqa: F401
    AROUSAL_COMBAT,  # noqa: F401
    AROUSAL_EVERY,  # noqa: F401
    AROUSAL_FALLS,  # noqa: F401
    AROUSAL_FIRE,  # noqa: F401
    AROUSAL_MIDDLE,  # noqa: F401
    AROUSAL_SUPPRESSED,  # noqa: F401
    ATTACK_CONE,  # noqa: F401
    ATTACK_IDLE,
    BLOAT,  # noqa: F401
    BLOAT_FADE,  # noqa: F401
    BLOAT_RANGE,  # noqa: F401
    BLOAT_SEEN,  # noqa: F401
    BONE,  # noqa: F401
    CALM,
    CALM_PATH,  # noqa: F401
    CHASE_AFTER,  # noqa: F401
    CHASE_ASKS,  # noqa: F401
    CHASE_RECENT,  # noqa: F401
    CLOCK_SEED,  # noqa: F401
    CLOCK_SPAN,  # noqa: F401
    COMBAT,
    COMBAT_FOR,  # noqa: F401
    COVER_EYE,  # noqa: F401
    COVER_FIRST,  # noqa: F401
    COVER_FOR,  # noqa: F401
    COVER_LISTED,  # noqa: F401
    COVER_LOOKS,
    COVER_LOW,  # noqa: F401
    COVER_NEAR,  # noqa: F401
    COVER_POSTURE,  # noqa: F401
    COVER_SEARCH,  # noqa: F401
    COVER_TRIES,  # noqa: F401
    COVER_WAYS,  # noqa: F401
    DARK_CROUCH,  # noqa: F401
    DARK_PRONE,  # noqa: F401
    DARK_PRONE_OVER,  # noqa: F401
    DEATH_ADDS,  # noqa: F401
    DEATH_CHANCE,  # noqa: F401
    DEATH_FALLS,  # noqa: F401
    DEATH_NAMES,  # noqa: F401
    DEATH_RANK,
    DROP_FACTORS,  # noqa: F401
    DROP_HIGH,  # noqa: F401
    DROP_LOW,  # noqa: F401
    DROPS_FIRE_FROM,  # noqa: F401
    ENGINE_TICK,
    EYES,  # noqa: F401
    FIGHT_ASKS,  # noqa: F401
    FIGHT_TURNS,  # noqa: F401
    FIRED_LATELY,  # noqa: F401
    FLEE_WITHIN,  # noqa: F401
    FOE_EVERY,  # noqa: F401
    FOE_FAR,  # noqa: F401
    FOE_STALE,  # noqa: F401
    FORGET,  # noqa: F401
    GUARD,
    GUARD_SECONDS,
    GUT,  # noqa: F401
    HEAD_ERROR,  # noqa: F401
    HEAD_RENEWS,  # noqa: F401
    HEAD_SPEED,  # noqa: F401
    HEAD_STILL,
    HIT_RANGE,  # noqa: F401
    HOLD,
    HOLD_LEAVES,
    HOLD_SLOT,
    HOLDER,  # noqa: F401
    HULL_MIDDLE,  # noqa: F401
    HULL_UP,  # noqa: F401
    HUNT_FROM,
    HUNT_RANK,
    HURRY_OVER,  # noqa: F401
    HURRY_PATH,  # noqa: F401
    IDLE,
    IDLE_FIRED,
    IDLE_KILL,  # noqa: F401
    IDLE_SLOT,  # noqa: F401
    IN_COMBAT,
    IN_PLACE,  # noqa: F401
    JUST_KNOWN,  # noqa: F401
    KEEPS_AIM,
    LAST_ROUNDS,  # noqa: F401
    LEAVE_GUARD,
    LEG_ENDS,  # noqa: F401
    LEG_EVERY,  # noqa: F401
    LIGHT_LOW,  # noqa: F401
    LIGHT_MEDIUM,  # noqa: F401
    LIGHT_RANK,
    LOOK,
    LOOK_AHEAD,  # noqa: F401
    LOOK_ASKED,  # noqa: F401
    LOOK_HIT,  # noqa: F401
    LOOK_LASTS,  # noqa: F401
    LOOK_ON,  # noqa: F401
    LOOK_SETTLES,  # noqa: F401
    LOOK_SHOT,  # noqa: F401
    LOST_KINDS,  # noqa: F401
    LOST_RANK,
    LOW_OVER,  # noqa: F401
    LOW_ROUNDS,  # noqa: F401
    MATE_MARGIN,  # noqa: F401
    MENACE_FIRES,  # noqa: F401
    MENACE_FITS,  # noqa: F401
    MENACE_MOST,  # noqa: F401
    MENACE_NEAR,  # noqa: F401
    MENACE_RANGE,  # noqa: F401
    MENACE_SHARES,  # noqa: F401
    MENACE_SHOT,  # noqa: F401
    MENACE_STEP,  # noqa: F401
    MENACE_WITHIN,  # noqa: F401
    NAME_AFTER,
    NAMED,
    NAMED_FOR,  # noqa: F401
    NAMED_PASSES,  # noqa: F401
    NAMED_RADIUS,  # noqa: F401
    OVER_EYE,  # noqa: F401
    PATH_EVERY,  # noqa: F401
    PLACE_APART,  # noqa: F401
    PLACE_ASKS,  # noqa: F401
    PLACE_DONE,  # noqa: F401
    PLACE_FOR,
    PLACES,
    POINT_BLANK,  # noqa: F401
    POINT_FOR,  # noqa: F401
    POINT_KINDS,  # noqa: F401
    POINT_RADIUS,  # noqa: F401
    POINT_RANK,
    POSTURE_AGAIN,
    POSTURES,
    PRONE_FROM,  # noqa: F401
    REACH,
    RETAKE,
    RETREAT_FOR,  # noqa: F401
    RETREAT_LENGTH,  # noqa: F401
    RETREAT_WAYS,  # noqa: F401
    RIFLE_MOVES,  # noqa: F401
    RIFLE_RANGES,
    RISE,
    RISE_EVERY,
    ROCKET_AFTER,  # noqa: F401
    ROCKET_AIM,  # noqa: F401
    ROCKET_GRACE,  # noqa: F401
    ROCKET_LIMIT,  # noqa: F401
    ROCKET_NEAREST,  # noqa: F401
    ROCKET_TURN_FOR,
    RUN_AGAIN,  # noqa: F401
    SCARED,
    SCARED_LOOK_LASTS,  # noqa: F401
    SHOT_CHANCE,  # noqa: F401
    SHOT_OPEN,  # noqa: F401
    SHOT_RANGE,  # noqa: F401
    SHOT_RANK,
    SHOT_SEEN,  # noqa: F401
    SHOT_WAIT,  # noqa: F401
    SIGHTS_HOLD,
    SIGHTS_LOOK,
    SIGHTS_PART,
    SILHOUETTE_CLOSE,  # noqa: F401
    SILHOUETTE_EVERY,  # noqa: F401
    SPAWN_GRACE,
    SPOT_AHEAD,  # noqa: F401
    SPOT_DROP,  # noqa: F401
    SPOT_FREE,  # noqa: F401
    SPOT_KEPT,  # noqa: F401
    SPOT_REACH,  # noqa: F401
    SPOT_WAIT,
    STANDS_FROM,
    STEADY,  # noqa: F401
    STEP_RANK,
    STEP_WAIT,  # noqa: F401
    STILL_SPEED,  # noqa: F401
    STILL_UNDER,  # noqa: F401
    STOCK_CVARS,  # noqa: F401
    SUPPRESS_BREAK,  # noqa: F401
    SUPPRESS_KNOWN,  # noqa: F401
    SUPPRESS_SECONDS,  # noqa: F401
    SUPPRESS_WIDE,  # noqa: F401
    SUPPRESSED,  # noqa: F401
    SWING,  # noqa: F401
    SWING_NOISE,  # noqa: F401
    TARGET_WIDTH,  # noqa: F401
    THINK,
    THINK_EVERY,
    THREAT_EVERY,  # noqa: F401
    THROW_AGAIN,
    THROW_FROM,
    THROW_RANGE,  # noqa: F401
    TOLERANCE,  # noqa: F401
    TOSS_BODY,  # noqa: F401
    TOSS_FALL,  # noqa: F401
    TOSS_NEAR,  # noqa: F401
    TOSS_RIM,  # noqa: F401
    TOSS_RISE,  # noqa: F401
    TOSS_SAMPLES,  # noqa: F401
    TOSS_SPEED,  # noqa: F401
    TOSS_TAIL,  # noqa: F401
    TOSS_WAYS,  # noqa: F401
    TOSSES,  # noqa: F401
    UNSEEN_LOW_ROUNDS,  # noqa: F401
    VIEW_AGAIN,  # noqa: F401
    VIEW_FAR,  # noqa: F401
    VIEW_LOOK,  # noqa: F401
    VIEW_PITCH,  # noqa: F401
    VIEW_STILL,  # noqa: F401
    VIEW_STOOD,  # noqa: F401
    VIEW_UP,  # noqa: F401
    VIEW_YAW,  # noqa: F401
    WALK_COVER,
    WALK_LOOK,
    WALK_TASK,
    WAY_STANDS,  # noqa: F401
    Places,
    SettingsChoice,
    StockParams,
    StockSettings,
    StockState,
    StockTables,
    _around,  # noqa: F401
    _by_id,  # noqa: F401
    _cover_tables,  # noqa: F401
    _difficulty,  # noqa: F401
    _floor_of,  # noqa: F401
    _guard_areas,  # noqa: F401
    _held_spots,  # noqa: F401
    _owners,
    _places,  # noqa: F401
    _retreat_table,  # noqa: F401
    _row,
    _somewhere_in,  # noqa: F401
    _spot_covers,  # noqa: F401
    _spots_of,  # noqa: F401
    cover_direction,  # noqa: F401
    named_areas,
    reached_areas,
    stock_tables,
    toss,  # noqa: F401
)
from mapgen.sim.climbs import stock_bot_policy
from mapgen.sim.explosive_use import (
    DANGERS,
    FIRE,  # noqa: F401
    INCENDIARY,  # noqa: F401
    LAUNCHER,
)
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxmotor import (
    armed_orders,
    scripted_reload,
)
from mapgen.sim.jaxscripted import (
    AttackTables,
    JaxTeamPolicy,
    PolicyFn,
    attack_state,
    attack_tables,
    jax_params,
    scripted_attackers,
)
from mapgen.sim.limits import MIN_REACTION
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    Policy,
    StageState,
    StockFacts,
    TeamObservations,
    TeamOrders,
    new_lives,
)
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import EngagementParams

# Each setting's two ends: the game's default and the owner's server, which runs the game's own rules.
STOCK_SETTINGS: Final[dict[str, tuple[float, float]]] = {
    n: (d, _owners(n, server_settings.load())) for n, d in _GAME_DEFAULTS.items()
}
# The owner's server with its respawn plugin's layer (``betterbots.cfg``). Off unless asked for: the engine-check runs
# that measured the game's stock bot had these values.
PLUGIN_SETTINGS: Final[dict[str, float]] = {n: _owners(n, server_settings.load().with_plugin()) for n in _GAME_DEFAULTS}


def stock_params(settings: SettingsChoice | tuple[tuple[str, float], ...] = "server", **values: float) -> StockParams:
    """The settings of our servers, the game's defaults, (`plugin`) our servers with the respawn plugin's bot
    settings, or (`drawn`) a draw for each round between the game's and the plugin's: training covers both, so that
    switching the plugin's layer on needs no new training. `values` fixes single ones. A tuple of (name, value) for
    every setting plays those: a recorded server's (`mapgen.sim.recorded`)."""
    if not isinstance(settings, str):
        given = dict(settings)
        if set(given) != set(STOCK_SETTINGS):
            raise ValueError(f"a set of stock settings names each one; differs in {set(given) ^ set(STOCK_SETTINGS)}")
        values, settings = {**given, **values}, "default"
    ends = {"default": (0, 0), "server": (1, 1), "drawn": (0, 2), "plugin": (2, 2)}[settings]
    unknown = sorted(set(values) - set(STOCK_SETTINGS))
    if unknown:
        raise ValueError(f"{unknown} are not settings of the stock bots")
    low, high = (
        StockSettings(
            **{n: jnp.float32(values.get(n, (*pair, PLUGIN_SETTINGS[n])[end])) for n, pair in STOCK_SETTINGS.items()}
        )
        for end in ends
    )
    return StockParams(low, high)


def stock_state(players: int, agents: int | None = None) -> StockState:
    """The stock defenders' state before their first call, for `players` of a round's `agents`."""
    count = 2 * players if agents is None else agents
    never = jnp.full((players, count), -jnp.inf, jnp.float32)
    return StockState(
        mode=jnp.zeros(players, jnp.int32),
        area=jnp.full(players, -1, jnp.int32),
        stage=jnp.full(players, -1, jnp.int32),
        leave_at=jnp.full(players, jnp.inf, jnp.float32),
        called=jnp.zeros(players, jnp.bool_),
        counter_since=jnp.full(players, jnp.nan, jnp.float32),
        known_at=never,
        seen_for=jnp.zeros((players, count), jnp.float32),
        where=jnp.full((players, count), -1, jnp.int32),
        where_at=jnp.zeros((players, count, 3), jnp.float32),
        seen_at=never,
        last_seen=jnp.full(players, -jnp.inf, jnp.float32),
        look_after=jnp.full(players, -jnp.inf, jnp.float32),
        health=jnp.zeros(players, jnp.float32),
        was_alive=jnp.zeros(players, jnp.bool_),
        saw_mate=jnp.zeros((players, players), jnp.bool_),
        positions=jnp.zeros((count, 3), jnp.float32),
        time=jnp.float32(jnp.nan),
        drawn=jnp.zeros(len(STOCK_SETTINGS), jnp.float32),
        target=jnp.full(players, -1, jnp.int32),
        since=jnp.zeros(players, jnp.float32),
        burst_end=jnp.full(players, -jnp.inf, jnp.float32),
        still=jnp.full(players, -jnp.inf, jnp.float32),
        off=jnp.zeros(players, jnp.float32),
        drift=jnp.zeros(players, jnp.float32),
        renew_at=jnp.full(players, -jnp.inf, jnp.float32),
        glide_rate=jnp.zeros((players, 3), jnp.float32),
        tracks_until=jnp.zeros(players, jnp.float32),
        sighted=jnp.zeros(players, jnp.bool_),
        aims_until=jnp.full(players, -jnp.inf, jnp.float32),
        bearing=jnp.zeros((players, 2), jnp.float32),
        rise_at=jnp.zeros(players, jnp.float32),
        aware=jnp.zeros(players, jnp.bool_),
        posture=jnp.zeros(players, jnp.int32),
        look_at=jnp.zeros((players, 3), jnp.float32),
        look_until=jnp.full(players, -jnp.inf, jnp.float32),
        look_first=jnp.zeros(players, jnp.bool_),
        alive_since=jnp.full(agents or players, jnp.inf, jnp.float32),
        rocket_foe=jnp.full(players, -1, jnp.int32),
        rocket_area=jnp.full(players, -1, jnp.int32),
        rocket_at=jnp.zeros((players, 3), jnp.float32),
        rocket_since=jnp.full(players, -jnp.inf, jnp.float32),
        rocket_up=jnp.zeros(players, jnp.bool_),
        rocket_busy=jnp.full(players, -jnp.inf, jnp.float32),
        lost_who=jnp.full(players, -1, jnp.int32),
        suppress_from=jnp.zeros((players, 3), jnp.float32),
        primary=jnp.full(players, -1, jnp.int32),
        foe=jnp.full(players, -1, jnp.int32),
        foe_at=jnp.full(players, -jnp.inf, jnp.float32),
        foe_line=jnp.zeros(players, jnp.bool_),
        foe_seen=jnp.full(players, -jnp.inf, jnp.float32),
        chased=jnp.full(players, -1, jnp.int32),
        ask_at=jnp.full(players, -jnp.inf, jnp.float32),
        turn_until=jnp.full(players, -jnp.inf, jnp.float32),
        attack_at=jnp.full(players, -jnp.inf, jnp.float32),
        view_since=jnp.full((players, count), jnp.nan, jnp.float32),
        known_since=jnp.full((players, count), jnp.nan, jnp.float32),
        chase_at=jnp.full(players, -jnp.inf, jnp.float32),
        suppress_until=jnp.full(players, -jnp.inf, jnp.float32),
        named=jnp.full(len(NAMED) * players, -1, jnp.int32),
        named_at=jnp.zeros((len(NAMED) * players, 3), jnp.float32),
        named_until=jnp.full(len(NAMED) * players, -jnp.inf, jnp.float32),
        thrown=jnp.zeros(len(NAMED) * players, jnp.bool_),
        point_at=jnp.float32(-jnp.inf),
        death_area=jnp.full(players, -1, jnp.int32),
        death_load=jnp.zeros(players, jnp.float32),
        death_at=jnp.full(players, -jnp.inf, jnp.float32),
        think_at=jnp.full(players, -jnp.inf, jnp.float32),
        tries=jnp.full(players, -1, jnp.int32),
        throw_at=jnp.full(players, -jnp.inf, jnp.float32),
        throw_until=jnp.full(players, -jnp.inf, jnp.float32),
        cover=jnp.full(players, -1, jnp.int32),
        cover_until=jnp.full(players, -jnp.inf, jnp.float32),
        attacks=jnp.zeros(players, jnp.bool_),
        scared=jnp.zeros(players, jnp.bool_),
        runs_off=jnp.zeros(players, jnp.bool_),
        fight=jnp.zeros(players, jnp.int8),
        fight_at=jnp.full(players, -1, jnp.int32),
        fight_until=jnp.full(players, -jnp.inf, jnp.float32),
        fight_low=jnp.full(players, jnp.inf, jnp.float32),
        fight_from=jnp.zeros((players, 2), jnp.float32),
        fight_leg=jnp.zeros(players, jnp.float32),
        post=jnp.full(players, -1, jnp.int32),
        post_until=jnp.full(players, -jnp.inf, jnp.float32),
        still_since=jnp.zeros(players, jnp.float32),
        idle_since=jnp.zeros(players, jnp.float32),
        walk_to=jnp.full(players, -1, jnp.int32),
        walk_rank=jnp.zeros(players, jnp.int8),
        walk_leg=jnp.full(players, jnp.inf, jnp.float32),
        turns_from=jnp.float32(jnp.nan),
        danger_since=jnp.full((players, DANGERS * count), jnp.inf, jnp.float32),
        flee_to=jnp.full(players, -1, jnp.int32),
        flee_until=jnp.full(players, -jnp.inf, jnp.float32),
        in_combat=jnp.zeros(players, jnp.bool_),
        arousal=jnp.zeros(players, jnp.float32),
        aroused_at=jnp.full(players, -jnp.inf, jnp.float32),
        fired_at=jnp.full(players, -jnp.inf, jnp.float32),
        sprints=jnp.zeros(players, jnp.bool_),
        low=jnp.zeros(players, jnp.int8),
        low_until=jnp.full(players, -jnp.inf, jnp.float32),
        silhouette_at=jnp.full(players, -jnp.inf, jnp.float32),
        silhouettes=jnp.full((players, count), silhouettes.UNREAD, jnp.int8),
        scan_at=jnp.full(players, -jnp.inf, jnp.float32),
        places=jnp.full((players, PLACES), -1, jnp.int32),
        place_ranks=jnp.zeros((players, PLACES), jnp.int8),
        place_until=jnp.zeros((players, PLACES), jnp.float32),
        stood_since=jnp.full(players, jnp.inf, jnp.float32),
        view_checked=jnp.full(players, -jnp.inf, jnp.float32),
        reloading=jnp.zeros(players, jnp.bool_),
        spawned_at=jnp.full(agents or players, -jnp.inf, jnp.float32),
        spawns=jnp.zeros(agents or players, jnp.int32),
    )


def drawn_posture(distance: Any, draw: Any) -> Any:
    """The posture (an index into `STANCES`) in which a bot attacks a target `distance` away, by an even `draw`."""
    (near, first), (far, last) = POSTURES
    share = jnp.clip((distance - near) / (far - near), 0.0, 1.0)[..., None]
    steps = jnp.cumsum(jnp.asarray(first) + share * (jnp.asarray(last) - jnp.asarray(first)), axis=-1)[..., :-1]
    return (draw[..., None] >= steps).sum(axis=-1).astype(jnp.int32)


def _shoot(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    target: Any,
    sees: Any,
    reads: Any,
    seen_for: Any,
    draws: Any,
    scared: Any,
    view_since: Any,
    attack_at: Any,
    spawned_at: Any,
) -> tuple[Any, Any, tuple[Any, Any], _Aim, Any]:
    """Whether each bot fires at its `target` (-1 for none), whether it has recognised it, how many degrees its aim is
    off (P x 2, yaw and pitch) and how that changes within the step (`TeamOrders.aim_path`), and the point its head is
    on (P x 3, without the aim error). `reads`: whether the light lets it fire at its target;
    `view_since`: since when it sees the target, NaN for one it does not see;
    `attack_at`: when its attack began; `spawned_at` (A): when each agent spawned."""
    now, has, who = obs.time, target >= 0, jnp.maximum(target, 0)
    line = obs.positions[who] - obs.positions[obs.players]
    stance, body = facts.agent_stance[who], facts.agent_body[who]
    new = has & (target != state.target)
    distance = jnp.linalg.norm(line, axis=1)
    # The attack delay starts again when the enemy comes back into view, and the head may have left them for a moment
    # (`CKnownEntity::UpdateVisibilityStatus`). The time of the aim error, `seen_for`, only goes on.
    since = jnp.where(new | sees, jnp.where(jnp.isnan(view_since), now, view_since), state.since)
    passed = jnp.where(jnp.isnan(state.time), 0.0, now - state.time)
    again = new | (has & (draws[:, 3] < -jnp.expm1(-POSTURE_AGAIN * passed)))
    posture = jnp.where(again, drawn_posture(distance, draws[:, 1]), state.posture)
    # The bot turns to its target once it has recognised it. That time runs from when it came to know of the target.
    known = state.known_since[jnp.arange(has.shape[0]), who]
    known_for = now - jnp.where(jnp.isnan(known), now, known)
    aware = has & (known_for >= settings.recognise - _SLACK)
    # What turns fast is the bot's view. A bot without a motor turns at once: its head counts as still from when it
    # recognised its target, and after that unless the direction to the target changes fast.
    straight = bearings(line)
    look = jnp.full_like(straight, jnp.nan) if facts.view is None else facts.view
    driven = ~jnp.isnan(look[:, 0])
    bearing = jnp.where(driven[:, None], look, straight)
    turned = jnp.abs(_apart(bearing, state.bearing)).max(axis=1)
    fast = (driven | (has & ~new)) & (turned > HEAD_STILL * passed + _SLACK)
    still = jnp.where(fast & ~jnp.isnan(state.time), now, state.still)
    still = jnp.where(new & ~driven, now + jnp.maximum(settings.recognise - known_for, 0.0), still)
    # Nobody knows when in a fight it first stands up: in the game's runs that came at any time of the period.
    rise_at = jnp.where(new, now + RISE_EVERY * draws[:, 4], state.rise_at)
    rises = has & (now >= rise_at - _SLACK)
    rise_at = jnp.where(rises, now + RISE_EVERY, rise_at)
    jolts = jnp.degrees(jnp.arctan(RISE / jnp.maximum(distance, 1.0))) > HEAD_STILL * ENGINE_TICK
    still = jnp.where(rises & jolts & (facts.agent_stance[obs.players] == _CROUCH), now, still)
    steady_for = jnp.maximum(now - still, 0.0)
    wanted = aim_offset(settings, distance, facts.agent_light[who], seen_for, steady_for)
    # `line` leads to the target, and a body that faces the shooter points back along it.
    turn = jnp.where(jnp.isnan(body), 0.0, body - jnp.arctan2(-line[:, 1], -line[:, 0]))
    goal = aim_error(distance, stance, wanted, turn, _eye_over(facts, obs, line))
    begins = aware & (new | ~state.aware)
    head, (error, path), ahead, track, asks = _turn_head(
        obs, facts, state, settings, who, begins, aware, still, wanted, goal, turn, look, passed, draws[:, 2], scared
    )
    # The game asks for all of this in one update: the attack delay is over, the head has been still for long enough and
    # the view is near enough to where it wants to aim. Each such update presses the trigger again for a burst's time.
    # A motor's view and the line it follows both lead from feet to feet, and the error counts from there.
    # The point the bot wants to aim at has the aim error in it, so the lag of the head and the kick are what counts.
    ranges = jnp.asarray(RIFLE_RANGES) if facts.gun_attacks is None else facts.gun_attacks[obs.players]
    wide = jnp.where(driven[:, None], _apart(look, straight), error) - goal
    kick = 0.0 if facts.aim_punch is None else facts.aim_punch
    wide = jnp.hypot(wide[:, 0], wide[:, 1] + kick)
    decides = aware & sees & (asks | ~scared) & (distance <= ranges[..., 2])
    # The first think of an attack turns the head, and the next one can fire.
    decides &= scared | (now - attack_at >= THINK - _SLACK)
    decides &= now - since >= first_shot_delay(settings, distance, ranges) - _SLACK
    decides &= now - spawned_at[who] >= SPAWN_GRACE - _SLACK
    raises = decides & (distance >= ranges[..., 0]) & (~driven | (_cosine(_apart(look, straight)) > SIGHTS_LOOK))
    good = (
        decides
        & reads
        & (~scared | (distance <= SIGHTS_PART * ranges[..., 2]) | (now < state.aims_until - _SLACK))
        & (steady_for >= steady_seconds(distance) - _SLACK)
        & (wide <= aim_tolerance(distance, seen_for, steady_for, settings.newthreat))
    )
    if obs.suppression is not None:
        good &= _keeps_fire(settings, obs.suppression, draws[:, 5])
    length = settings.burst_min + (settings.burst_max - settings.burst_min) * draws[:, 0]
    burst_end = jnp.where(good, now + length, state.burst_end)
    fires = aware & (now < burst_end - _SLACK)
    aim = _Aim(
        target.astype(jnp.int32),
        since,
        burst_end,
        still,
        *head,
        bearing,
        posture,
        rise_at,
        aware,
        *track,
        jnp.where(raises, now + SIGHTS_HOLD, state.aims_until),
    )
    return fires, aware, (error, path), aim, obs.positions[who] + ahead


def stock_defenders(tables: StockTables) -> PolicyFn:
    """The stock-defender policy on a map's tables."""
    return functools.partial(_stock_defend, tables)


@stock_bot_policy
def _stock_defend(  # noqa: PLR0915 - one decision, in the engine's order
    tables: StockTables, obs: TeamObservations, state: StockState, params: StockParams, key: jax.Array
) -> tuple[TeamOrders, StockState]:
    now, agents = obs.time, obs.positions.shape[0]
    count = obs.alive.shape[0]
    live = obs.alive & obs.active
    stage = jnp.where(obs.objective_index >= 0, obs.objective_index, 0)
    # A new life starts without what the old one knew.
    again = obs.alive & new_lives(obs)
    state = state._replace(
        stage=jnp.where(again, -1, state.stage),
        mode=jnp.where(again, IDLE, state.mode),
        known_at=jnp.where(again[:, None], -jnp.inf, state.known_at),
        target=jnp.where(again, -1, state.target),
        look_after=jnp.where(again, -jnp.inf, state.look_after),
        burst_end=jnp.where(again, -jnp.inf, state.burst_end),
        aims_until=jnp.where(again, -jnp.inf, state.aims_until),
        arousal=jnp.where(again, 0.0, state.arousal),
        attacks=state.attacks & ~again,
        scared=state.scared & ~again,
        fight=jnp.where(again, NO_FIGHT, state.fight).astype(jnp.int8),
        aware=state.aware & ~again,
        look_at=jnp.where(again[:, None], 0.0, state.look_at),
        glide_rate=jnp.where(again[:, None], 0.0, state.glide_rate),
        fired_at=jnp.where(again, -jnp.inf, state.fired_at),
        low_until=jnp.where(again, -jnp.inf, state.low_until),
        silhouette_at=jnp.where(again, -jnp.inf, state.silhouette_at),
        was_alive=state.was_alive & ~again,
    )
    facts = no_facts(obs) if obs.stock is None else obs.stock
    foes = facts.agent_alive & ~jnp.zeros(agents, jnp.bool_).at[obs.players].set(True)
    draws = jax.random.uniform(key, (count, _DRAWS))
    # The round's settings, drawn once from the round's own key.
    drawn = jnp.where(
        jnp.isnan(state.time), jax.random.uniform(jax.random.fold_in(key, 1), state.drawn.shape), state.drawn
    )
    settings = StockSettings(*(low + (high - low) * d for low, high, d in zip(*params, drawn, strict=True)))
    settings, arousal, aroused_at = _aroused(obs, state, settings, live)
    scanned, scan_at = _scan(obs, facts, state, settings)
    # In the dark a bot does not see an enemy with a dark silhouette. Without the map's key it sees them all.
    obs = obs._replace(enemies=obs.enemies & ~(tables.night & (scanned == silhouettes.DARK)))

    # A dead bot forgets everything; so does every bot its task when a new stage begins.
    fresh = ~live | (state.stage != stage)
    mode = jnp.where(fresh, IDLE, state.mode)
    area = jnp.where(fresh, -1, state.area)
    leave_at = jnp.where(fresh, jnp.inf, state.leave_at)
    called = state.called & ~fresh
    look_after = jnp.where(live, state.look_after, -jnp.inf)

    know = _learn(tables, obs, facts, state, settings, foes, live)
    seen = obs.enemies & live[:, None] & foes[None, :]
    sees = seen.any(axis=1)
    nearest = jnp.where(seen, obs.squared_distance, jnp.inf).argmin(axis=1)
    # Only the sight of an enemy takes a holder off its spot, no news of one and nothing it hears.
    holding = mode == HOLD
    fights = live & ~jnp.isneginf(know.known_at).all(axis=1) & (sees | ~holding)
    threat = jnp.where(sees, nearest, know.known_at.argmax(axis=1)).astype(jnp.int32)
    there = obs.nav_area == area

    look = _look(obs, facts, state, settings, foes, live, know)

    # What the engine's events call the bot to. A bot in a fight, on guard or at its hiding spot goes
    # there later.
    places, wait = _alerted(obs, facts, state, settings, foes, draws)
    look_after = jnp.where(live & (wait > 0), now + wait, look_after)
    rows, before = jnp.arange(count), jnp.maximum(state.target, 0)
    loses = (state.target >= 0) & foes[before] & ~seen[rows, before]
    places = jnp.concatenate([places, jnp.where(loses, facts.agent_area[before], -1)[:, None]], axis=1)
    # The bots go only where the defenders of the stage can go: the walk tables hold no other area.
    places = jnp.where(live[:, None] & _goes_to(tables, stage, places), places, -1)
    ranks = jnp.asarray([STEP_RANK, LIGHT_RANK, SHOT_RANK, DEATH_RANK, LOST_RANK], jnp.int8)
    kept = _Places(jnp.where(fresh[:, None], -1, state.places), state.place_ranks, state.place_until)
    # An enemy ends the look at a place, as the arrival there does.
    kept = _listed(tables, obs, kept, places, ranks, live & (mode == LOOK) & (there | fights))
    # A bot on guard, on its way there too, or on its way round the point does so first (`CINSBotGuardCP::Update` and
    # `CINSBotCaptureCP::Update` never ask for the list).
    guards = (mode == GUARD) | (mode == RETAKE)
    alerted = live & ~fights & ~holding & ~guards & (kept.places[:, 0] >= 0)

    # A task ends: a fight with nobody left to fight, a look with no place left, a guard or a hiding spot in its time.
    capturing = _capturing(tables, obs, stage, foes)
    stay = jnp.where(mode == GUARD, _between(GUARD_SECONDS, draws[:, 3]), _between(SPOT_WAIT, draws[:, 3]))
    leave_at = jnp.where(guards & there & jnp.isinf(leave_at), now + stay, leave_at)
    # Attackers in the zone call a guard away.
    call = (mode == GUARD) & capturing & ~called
    leave_at = jnp.where(call, jnp.minimum(leave_at, now + _between(LEAVE_GUARD, draws[:, 4])), leave_at)
    called = called | call
    clock = server_clock(facts.round_key) + now
    thinks = holding & capturing & (idle_draw(obs.players, clock, HOLD_SLOT) < HOLD_LEAVES)
    leaves = thinks & (draws[:, 4] * LEAVE_GUARD[1] < jnp.nan_to_num(now - state.time))
    leaves |= guards & (now >= leave_at - _SLACK)
    over = leaves | (mode == IDLE) | ((mode == COMBAT) & ~fights) | ((mode == LOOK) & (kept.places[:, 0] < 0))
    # A bot that leaves its hiding spot or its guard goes to the listed places first.
    alerted |= leaves & ~fights & (kept.places[:, 0] >= 0)
    free = live & ~fights & ~alerted & over

    # The next task of a free bot.
    since = jnp.where(obs.counterattack & free & jnp.isnan(state.counter_since), now, state.counter_since)
    since = jnp.where(obs.counterattack & live, since, jnp.nan)
    start, sure = HUNT_FROM
    hunts = obs.counterattack & (draws[:, 5] < jnp.clip((now - since - start) / (sure - start), 0.0, 1.0)) & foes.any()
    to_point = jnp.linalg.norm(obs.positions - tables.objective[stage], axis=1)
    leader = facts.agent_area[jnp.where(foes, to_point, jnp.inf).argmin()]
    contested = capturing
    retakes = obs.counterattack & ~contested
    quiet = ~obs.counterattack & ~contested
    holds = quiet & (facts.kit_class == _holder_class()) & (tables.holds.total[stage] > 0)
    guarding = quiet & ~holds & (idle_draw(obs.players, clock) < 0.5)
    pick = _pick(tables.zone_areas, stage, draws[:, 6])
    goal = jnp.where(
        hunts,
        leader,
        jnp.where(
            contested,
            pick,
            jnp.where(
                retakes,
                _pick(tables.spots, stage, draws[:, 6]),
                jnp.where(
                    holds,
                    _pick(tables.holds, stage, draws[:, 6]),
                    jnp.where(guarding, _pick(tables.guards, stage, draws[:, 6]), -1),
                ),
            ),
        ),
    )
    task = jnp.select([hunts | contested, retakes, holds, guarding], [LOOK, RETAKE, HOLD, GUARD], IDLE)
    mode = jnp.where(free, jnp.where(goal >= 0, task, IDLE), mode)
    area = jnp.where(free, goal, area)
    leave_at = jnp.where(free, jnp.inf, leave_at)
    called = called & ~free
    # The walk to an attacker or to the contested point is a look at a place too, which others can come before.
    goes = free & (hunts | contested) & _goes_to(tables, stage, goal)
    first = _Places(goal, jnp.where(hunts, HUNT_RANK, POINT_RANK), now + PLACE_FOR)
    kept = _Places(
        *(
            old.at[:, 0].set(jnp.where(goes, one, old[:, 0]).astype(old.dtype))
            for old, one in zip(kept, first, strict=True)
        )
    )
    mode = jnp.where(alerted, LOOK, jnp.where(fights, COMBAT, mode))
    area = jnp.where(alerted, kept.places[:, 0], area)

    # A fighting bot stands while it sees an enemy or has just lost one, then goes where it last knew them.
    strikes, goes_on, asks, suppressed, breaks, engaged = _engage(
        obs, facts, state, settings, know, seen, fights, arousal >= SCARED
    )
    chases = fights & (engaged.chased >= 0)
    area = jnp.where(fights, jnp.where(chases, know.where[jnp.arange(count), jnp.maximum(engaged.chased, 0)], -1), area)
    lost = ((mode == LOOK) | (mode == COMBAT)) & (area >= 0) & ~_goes_to(tables, stage, area)
    mode = jnp.where(lost & (mode == LOOK), IDLE, mode)
    area = jnp.where(lost, -1, area)

    settled = (guards | holding) & there & (mode == state.mode)
    # Its head follows a target that it recognised for the time of its look, whether it sees it or not
    # (`PlayerBody::Upkeep`): on the way from an old point to a new target the enemy leaves its view.
    mine, old = jnp.arange(count), jnp.maximum(state.target, 0)
    foe = jnp.maximum(engaged.foe, 0)
    turning = live & fights & (engaged.foe >= 0) & (now < engaged.turn_until - _SLACK)
    look = look._replace(
        look_at=jnp.where(turning[:, None], obs.positions[foe], look.look_at),
        look_until=jnp.where(turning, engaged.turn_until, look.look_until),
        look_first=look.look_first | turning,
    )
    sees_foe = (engaged.foe >= 0) & seen[mine, foe]
    follows = live & ~sees_foe & state.aware & (state.target >= 0) & foes[old] & facts.agent_open[mine, old]
    follows &= (state.target == engaged.foe) & (now - engaged.foe_seen < KEEPS_AIM - _SLACK)
    enemy_at = jnp.where(fights, know.where[jnp.arange(count), threat], -1)
    still_since = _still_since(obs, state)
    # An attack ends without its enemy, in which a bot does nothing, and for each action that comes before it.
    keeps = goes_on & (state.fight != NO_FIGHT)
    keeps &= now - jnp.maximum(still_since, state.fired_at + IDLE_FIRED) <= ATTACK_IDLE + _SLACK
    spot = _hiding_spot(tables, obs, enemy_at)
    way_off = _way_off(tables, obs, obs.positions[threat])
    attacks, scared, scared_to, scared_until, scared_off = _scared(
        obs, state, arousal, fights, keeps, strikes, asks, spot, way_off
    )
    reload = scripted_reload(obs, share=0.0)
    cover, until = jnp.full(count, -1, jnp.int32), jnp.full(count, -jnp.inf, jnp.float32)
    away = low_off = jnp.zeros(count, jnp.bool_)
    if reload is not None:
        unseen = ~sees & ~attacks & ~chases & (now >= state.suppress_until - _SLACK)
        cover, until, now_reloads, low_off = _take_cover(obs, state, fights, spot, way_off, unseen)
        away = until > -jnp.inf
    # One that runs off for want of cover looks at nobody and fires no round.
    runs_off = jnp.where(away, low_off, scared_off)
    begins = attacks & ~(state.attacks & keeps)
    # Only an attack and a retreat turn it to its enemy.
    target = jnp.where(sees_foe & (attacks | scared), engaged.foe, jnp.where(follows, state.target, -1))
    target = jnp.where(runs_off, -1, target)
    nearest = jnp.where(sees_foe, foe, nearest)
    spawns = state.spawns if facts.agent_spawns is None else facts.agent_spawns
    spawned_at = jnp.where((spawns != state.spawns) & ~jnp.isnan(state.time), now, state.spawned_at)
    in_view = know.seen_for[mine, jnp.maximum(target, 0)]
    reads = ~tables.night | silhouettes.readable(scanned[mine, jnp.maximum(target, 0)], in_view)
    fires, aware, (error, path), aim, head_at = _shoot(
        obs,
        facts,
        state,
        settings,
        target,
        sees_foe,
        reads,
        in_view,
        jnp.concatenate(
            [draws[:, 7:9], *(jax.random.uniform(jax.random.fold_in(key, k), (count, n)) for k, n in ((2, 3), (9, 1)))],
            axis=1,
        ),
        scared,
        engaged.view_since[mine, foe],
        engaged.attack_at,
        spawned_at,
    )
    # In its cover a scared bot fires no round: the retreat ends there before it comes to its fire, and the fight starts
    # it again (`CINSBotRetreatToCover::Update`).
    fires &= sees & ~runs_off & ~(scared & (scared_to == obs.nav_area))
    look = look._replace(look_at=jnp.where(aware[:, None], head_at, look.look_at))
    # Until it recognises an enemy it does not turn to them.
    target = jnp.where(aware, target, -1)
    calm = jnp.ones(count, jnp.bool_) if obs.suppression is None else obs.suppression < STANDS_FROM
    danger_since, flee_to, flee_until = _flee(obs, facts, state, settings, spot)
    flees = flee_to >= 0
    # When it looks for a throw or a rocket, and round which enemy. One that throws, holds its launcher, runs from a
    # grenade or is stopped by a flash looks again as soon as that is over.
    recent = (engaged.primary >= 0) & (now - know.seen_at[mine, jnp.maximum(engaged.primary, 0)] < CALM - _SLACK)
    main = jnp.maximum(engaged.primary, 0)
    first_look = jax.random.uniform(jax.random.fold_in(key, 8), (count,)) * THINK_EVERY[0]
    think_at = jnp.where(live & jnp.isneginf(state.think_at), now + first_look, state.think_at)
    think_at = jnp.where(live, think_at, -jnp.inf)
    acts = flees | state.rocket_up | (now < jnp.maximum(state.rocket_busy, state.throw_until))
    acts = acts if facts.flashed is None else acts | facts.flashed
    due = live & ~acts & (now >= think_at - _SLACK)
    free = now >= jnp.maximum(state.throw_at, state.rocket_since) + THROW_AGAIN - _SLACK
    throws = begun = jnp.zeros(count, jnp.bool_)
    throw_kind = throw_area = throw_at = None
    nades = _Throws(*(getattr(state, name) for name in _Throws._fields))
    if obs.explosives is not None:
        # The fight names the place of its enemy while it waits before it goes after them.
        names = fights & ~sees_foe & (engaged.foe >= 0) & ~chases & (now < engaged.chase_at - _SLACK)
        names &= now - engaged.foe_seen >= NAME_AFTER - _SLACK
        names &= True if facts.agent_sprints is None else ~facts.agent_sprints[foe]
        # At its firing position it does so as it goes to reload.
        crouches = live & state.attacks & (state.fight == FROM_COVER) & ~jnp.isinf(state.fight_low)
        names |= crouches & fights & (engaged.foe >= 0) & (until > -jnp.inf) & jnp.isneginf(state.cover_until)
        lost = jnp.where(names, know.where[mine, foe], -1)
        # Its worst enemy keeps it from a throw while they are near or aim at it. A throw comes before the
        # way to cover.
        apart = jnp.linalg.norm(obs.positions[main] - obs.positions[obs.players], axis=1)
        may = ~recent | ((apart > THROW_FROM) & ~_aims_at_it(obs, facts, main))
        phase = obs.players * 0.618034
        asks_there = jnp.floor(now / COVER_LOOKS + phase) > jnp.floor(state.time / COVER_LOOKS + phase)
        tests = (due & may) | (crouches & ~away & asks_there) | (state.tries >= 0)
        throw_kind, throw_area, throw_at, nades = _throw(
            tables, obs, facts, state, stage, lost, know.where_at[mine, foe], tests & live & ~acts & free, key
        )
        throw_to = jnp.where(jnp.isnan(throw_at[:, :3]), tables.centers[_row(tables, throw_area)], throw_at[:, :3])
        begun = throw_kind >= 0
        # The head goes to that place, and stays there until the grenade left.
        look = look._replace(
            look_at=jnp.where(begun[:, None], throw_to, look.look_at),
            look_until=jnp.where(begun, nades.throw_until, look.look_until),
            look_first=look.look_first | begun,
        )
        # A bot that throws asks for no walk.
        throws = live & (now < nades.throw_until - _SLACK)
        held_look = throws & ~begun
        look = look._replace(
            look_at=jnp.where(held_look[:, None], state.look_at, look.look_at),
            look_until=jnp.where(held_look, state.throw_until, look.look_until),
        )
    seeks = nades.tries >= 0
    looks = due & free & recent & ~begun & ~seeks
    rockets, tries, busy, rocket = _fire_rocket(tables, obs, facts, state, settings, foes, main, looks)
    # A bot that runs away fires no rocket.
    rockets &= ~flees
    if throw_kind is not None and throw_area is not None and throw_at is not None:
        throw_kind = jnp.where(rockets, LAUNCHER, throw_kind).astype(jnp.int32)
        throw_area = jnp.where(rockets, state.rocket_area, throw_area).astype(jnp.int32)
        throw_at = throw_at.at[:, :3].set(jnp.where(rockets[:, None], state.rocket_at, throw_at[:, :3]))
    in_combat = fights | state.in_combat | (now - state.fired_at <= IN_COMBAT)
    every = jnp.where(in_combat, *THINK_EVERY)
    nades = nades._replace(think_at=jnp.where(due & ~begun & ~tries & ~seeks, now + every, think_at))
    # With the launcher in its hands, or while it throws, a bot stands and fires no gun. With the launcher it still
    # looks at its enemy.
    stands, fires, target = busy | throws, fires & ~(busy | throws), jnp.where(throws, -1, target)
    # Until it presses the button its head turns fast. A throw is pressed as it is ordered.
    snaps = begun | (rocket.rocket_up & (now - rocket.rocket_since < ROCKET_TURN_FOR))
    seen_target = jnp.where(sees & aware, nearest, -1)
    hides = settled & (mode != GUARD)
    posture = _postures(
        tables,
        obs,
        facts,
        state,
        mode,
        area,
        key,
        target=seen_target,
        settled=hides,
        recognise=settings.recognise,
        settings=settings,
    )
    sprints = posture.sprints
    if reload is not None:
        # A bot on its way to cover runs all the way, and one without cover stands. In a retreat only it decides about
        # the reload.
        area, sprints = jnp.where(away, cover, area), jnp.where(away, (cover >= 0) & ~throws, sprints)
        stands = jnp.where(away, (cover < 0) | busy | throws, stands)
        reload = jnp.where(away, now_reloads, reload) & ~throws
    # One that is scared goes there too, and fires on the way. One that can go nowhere stands.
    stands |= scared & scared_off & (scared_to < 0) & ~away
    retreats = scared & (scared_to >= 0) & ~away
    cover, until = jnp.where(retreats, scared_to, cover), jnp.where(retreats, scared_until, until)
    area, sprints = jnp.where(retreats, scared_to, area), jnp.where(retreats, ~sees, sprints)
    away |= retreats
    sprints = sprints if reload is None else sprints & ~reload
    # A bot that fires at a lost enemy's place begins no walk, and fires on there when an enemy shows up for a moment. A
    # throw, a rocket and the run from a grenade come first and only hold it up. The way to cover and fear, with or
    # without a way to go, end it.
    suppress_at, swing, lost_enemy = _suppress(
        obs, facts, state, know, suppressed, breaks, engaged.foe, busy | throws | flees, away | scared, key
    )
    suppresses = ~jnp.isnan(suppress_at[:, 0])
    # That place is where its head is on, too.
    look_at = jnp.where(suppresses[:, None], jnp.nan_to_num(suppress_at), look.look_at)
    stands, fires = stands | suppresses, fires & ~suppresses
    target, error = jnp.where(suppresses, -1, target), jnp.where(suppresses[:, None], swing, error)
    # What it does in its attack, unless something else comes first.
    fight, moves = _fight(
        tables,
        obs,
        facts,
        state,
        fights=fights & ~chases & ~(busy | throws | away | flees | suppresses),
        attacks=attacks,
        begins=begins,
        sees=sees,
        enemy=jnp.where(sees[:, None], obs.positions[nearest], tables.centers[_row(tables, enemy_at)]),
        enemy_at=enemy_at,
        still_since=still_since,
        posture=jnp.where(calm, aim.posture, 0),
        stage=stage,
        key=key,
    )
    in_fight = fight.fight != NO_FIGHT
    area, sprints = jnp.where(in_fight, moves.area, area), jnp.where(in_fight, moves.sprints, sprints)
    stands, fires = stands | (in_fight & (moves.area < 0)), fires & ~moves.holds
    # It runs all the way and does nothing else. After that it goes on with its task, at the place of that task.
    task_area = area
    area, sprints = jnp.where(flees, flee_to, area), sprints | flees
    # A dead bot keeps its posture. One that sees an enemy does not sprint, but the way to cover or from a grenade does.
    runs = away | flees
    posture = _Posture(
        jnp.where(live, sprints, state.sprints),
        jnp.where(live, jnp.where(runs, 0, posture.low), state.low).astype(jnp.int8),
        jnp.where(runs, -jnp.inf, posture.low_until),
        posture.silhouette_at,
    )
    sprints = posture.sprints
    hurry = jnp.where(sprints & (~sees | away | flees | in_fight), 0.0, jnp.inf)
    fires, target = fires & ~flees, jnp.where(flees, -1, target)
    reload = None if reload is None else reload & ~flees
    halt = obs.nav_area if facts.halt is None else facts.halt
    # Its legs go on with the walk they were asked for, whatever it does now, unless that ends the walk.
    own_path = ((mode == GUARD) | (mode == HOLD)) & (area >= 0) & ~stands & ~away
    asks = jnp.where(live & ~stands & ~flees & ~own_path, area, -1)
    turn = _path_turns(now, state.turns_from, jnp.broadcast_to(obs.active, (count,)).sum(), count)
    walk = _walk(
        state,
        obs.nav_area,
        obs.positions[obs.players],
        asks=asks,
        turn=turn,
        rank=jnp.select(
            [away | (in_fight & (fight.fight == INTO_COVER)), (mode == LOOK) & ~in_fight],
            [WALK_COVER, WALK_LOOK],
            WALK_TASK,
        ),
        leg=jnp.where(in_fight & (fight.fight == ADVANCE), fight.fight_leg, jnp.inf),
        fight=fight,
        ends=~live
        | flees
        | busy
        | own_path
        | (in_fight & (fight.fight == PLACE))
        | (away & jnp.isneginf(state.cover_until))
        | (scared & ~away),
    )
    # A bot that waits for its turn and has no walk stands meanwhile.
    waits = (asks >= 0) & (asks != obs.nav_area) & ~turn
    stops = (stands | waits) & (walk.walk_to < 0)
    way = jnp.where(walk.walk_to >= 0, walk.walk_to, jnp.where(area >= 0, area, obs.nav_area))
    goal = jnp.where(flees, area, jnp.where(stops, halt, way))
    fights_in = attack_stance(jnp.where(calm, aim.posture, 0), jnp.where(stops, -1, goal), obs.nav_area)
    stance = jnp.where(sees | follows, fights_in, jnp.where(settled & ~flees, _CROUCH, posture.low))
    stance = jnp.where(in_fight & (moves.stance >= 0), moves.stance, stance)
    stance = jnp.where(jnp.isneginf(posture.low_until), stance, posture.low)
    orders = TeamOrders(
        move_area=jnp.where(live, goal, -1).astype(jnp.int32),
        stance=jnp.where(live, stance, 0).astype(jnp.int32),
        aim_agent=target.astype(jnp.int32),
        fire=fires,
        reload=reload,
        hurry_over=hurry,
        route_kind=jnp.where(runs, botpath.FASTEST, jnp.asarray(_ROUTES, jnp.int32)[mode]),
        aim_error=error,
        aim_path=path,
        # The fight presses for the sights as it begins an attack (`CINSBotCombat::Update`), and nothing does before
        # that, on a retreat or in a chase.
        hip=fights & ~attacks & ~suppresses & (now >= aim.aims_until - _SLACK),
        view_kick=jnp.full(count, settings.view_kick, jnp.float32),
        turn_rate=jnp.where(in_combat, settings.turn_fight, settings.turn_idle)
        * jnp.where(snaps, ACTION_TURN, 1.0)
        * arousal_factor(arousal, settings.turn_calm, settings.turn_middle, settings.turn_high),
        aim_group=jnp.full(count, bullet_hits.CENTRE_LINE, jnp.int32),
        look=jnp.concatenate(
            [(live & (target < 0) & ~suppresses & (now < look.look_until - _SLACK))[:, None], look.look_at], axis=1
        ),
        throw_kind=throw_kind,
        throw_area=throw_area,
        throw_at=throw_at,
        suppress_at=suppress_at,
    )
    new = StockState(
        idle_since=state.idle_since,
        mode=mode.astype(jnp.int32),
        area=task_area.astype(jnp.int32),
        stage=jnp.broadcast_to(stage, (count,)).astype(jnp.int32),
        leave_at=leave_at,
        called=called,
        counter_since=since,
        **know._asdict(),
        **aim._asdict(),
        **look._replace(look_at=look_at)._asdict(),
        **rocket._asdict(),
        **lost_enemy._asdict(),
        **engaged._asdict(),
        **nades._asdict(),
        cover=cover,
        cover_until=until,
        attacks=attacks,
        scared=scared,
        runs_off=runs_off,
        **fight._asdict(),
        **walk._asdict(),
        danger_since=danger_since,
        flee_to=flee_to,
        flee_until=flee_until,
        drawn=drawn,
        # The fight of the last call is over when a living bot has another task now.
        in_combat=jnp.where(live, (mode == COMBAT) | (state.in_combat & (state.mode != COMBAT)), state.in_combat),
        arousal=arousal,
        aroused_at=aroused_at,
        fired_at=jnp.where(fires | suppresses, now, state.fired_at),
        **posture._asdict(),
        **kept._asdict(),
        look_after=look_after,
        health=facts.health,
        was_alive=obs.alive,
        saw_mate=facts.sees_teammate,
        silhouettes=scanned,
        scan_at=scan_at,
        positions=obs.positions,
        time=now,
        turns_from=now,
        spawned_at=spawned_at,
        spawns=spawns,
    )
    # An action of the game starts again its idle time: an attack, a fight, a look at a place, a chase, a retreat.
    starts = begins | ((mode != state.mode) & ((mode == LOOK) | (mode == COMBAT)))
    starts |= (chases & (state.chased < 0)) | (away & jnp.isneginf(state.cover_until))
    idle_since, idles_out = _idle_kill(
        tables, obs, facts, state, foes, again | settled | starts | fires | suppresses | busy | throws
    )
    orders = orders._replace(suicide=idles_out)
    new = new._replace(idle_since=idle_since)
    # Nor does a bot that throws, or runs from a grenade, change its weapon or go at an enemy with its knife.
    armed = armed_orders(obs, orders, busy=busy | throws | flees)
    return _stand_flashed(obs, facts, state, armed, new)


# The routes and the stock tables depend on the map and on the route limits alone, never on a fit candidate, and
# building them (node-disjoint paths over the walk graph) takes seconds on a real map. A fit builds the policies
# of many candidates of one map, so the tables are kept for the last maps built. The entry holds the map, so
# its `id` is not reused while it is kept.
_TABLE_MAPS: Final = 16
_tables_kept: OrderedDict[tuple[int, int, float], tuple[SimMap, tuple[AttackTables, StockTables, list[int]]]] = (
    OrderedDict()
)
_tables_lock = threading.Lock()


def _map_tables_of(sim_map: SimMap, attack: ScriptedParams) -> tuple[AttackTables, StockTables, list[int]]:
    """The attack routes, the stock tables and the sorted nav areas they name, for the map and the route
    limits of `attack`; built once and kept."""
    key = (id(sim_map), attack.max_routes, attack.detour_limit)
    with _tables_lock:
        held = _tables_kept.get(key)
        if held is not None and held[0] is sim_map:
            _tables_kept.move_to_end(key)
            return held[1]
        attack_table = attack_tables(sim_map, RouteBook(attack))
        tables = stock_tables(sim_map)
        named = np.concatenate([np.asarray(attack_table.waypoints).ravel(), np.asarray(named_areas(tables), np.int32)])
        value = (attack_table, tables, sorted({int(a) for a in named if a >= 0}))
        _tables_kept[key] = (sim_map, value)
        while len(_tables_kept) > _TABLE_MAPS:
            _tables_kept.popitem(last=False)
        return value


def stock_policies(
    sim_map: SimMap,
    *,
    attackers: int,
    defenders: int,
    attack: ScriptedParams = DEFAULT_PARAMS,
    defend: StockParams | None = None,
) -> JaxPolicies:
    """The scripted attackers and the stock defenders as the JAX core's policy hook."""
    attack_table, tables, named = _map_tables_of(sim_map, attack)
    stages = len(sim_map.stages)
    teams = {
        attackers: JaxTeam(
            scripted_attackers(attack_table), lambda players: attack_state(players, stages), jax_params(attack)
        ),
        defenders: JaxTeam(stock_defenders(tables), stock_state, defend if defend is not None else stock_params()),
    }
    return JaxPolicies(sim_map, teams, named)


@stock_bot_policy
class StockDefenderFactory:
    """The stock defenders, batch form only; tables are built once per map."""

    def __init__(self, params: StockParams | None = None) -> None:
        self.params = params if params is not None else stock_params()

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def tables(self, sim_map: SimMap) -> StockTables:
        return stock_tables(sim_map)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        fn = stock_defenders(self.tables(sim_map))
        return JaxTeamPolicy(fn, lambda players, _: stock_state(players), self.params, seeds)


# The calibration fit vector with the stock defenders: (name, low, high), in vector order. The defender bounds wait on
# the engine rerun with working puppets. The physics are fixed inputs (the stock theater values), the attackers play as
# the engine's puppets were set up, and what the stock bots do is read from the game, so none of these is fitted.
FIT_PARAMETERS: Final = (
    ("engagement_correction", 0.5, 2.0),  # multiplies every weapon's kill rate, both sides
    ("defender_reaction", 0.1, 1.5),  # defenders' reaction, seconds
    ("defender_rate_scale", 0.2, 5.0),  # multiplies the defenders' kill rate on top of engagement_correction
)
# The range a fitted value is expected in; the calibration report flags a value outside it. A correction far
# from 1 says the engagement model, not the theater, is off.
EXPECTED_RANGES: Final = {"engagement_correction": (0.8, 1.25)}
# The attackers' reaction: the puppets' configured reaction time (`mapgen.build.puppet_level0.AimKnobs`
# uses the same limit). Their route spread and aggression stay at the scripted defaults.
ATTACKER_REACTION: Final = MIN_REACTION


class FitInputs(NamedTuple):
    """What one fit vector sets: the engagement params, the attackers' params, the stock defenders'
    params (traced), and each side's reaction and kill-rate multiplier for `JaxEngagement`."""

    engagement: EngagementParams
    attack: ScriptedParams
    defend: StockParams
    attacker_reaction: float
    defender_reaction: float
    defender_rate_scale: float

    def reactions(self, teams: Sequence[int], defenders: int) -> list[float]:
        return [self.defender_reaction if t == defenders else self.attacker_reaction for t in teams]

    def rate_scales(self, teams: Sequence[int], defenders: int) -> list[float]:
        return [self.defender_rate_scale if t == defenders else 1.0 for t in teams]


def fit_inputs(vector: Sequence[float]) -> FitInputs:
    """The inputs of a fit vector in `FIT_PARAMETERS` order."""
    if len(vector) != len(FIT_PARAMETERS):
        raise ValueError(f"a fit vector has {len(FIT_PARAMETERS)} values, not {len(vector)}")
    correction, d_reaction, d_rate = (float(v) for v in vector)
    base = EngagementParams()
    engagement = EngagementParams(
        base_rate=tuple((w, v * correction) for w, v in base.base_rate),
        reaction_time=ATTACKER_REACTION,
    )
    attack = replace(DEFAULT_PARAMS, reaction=ATTACKER_REACTION)
    # The engine rounds that the fit compares with come from the round server, which runs the game's defaults: named
    # here, so that a change of the simulator's default moves no calibration.
    return FitInputs(engagement, attack, stock_params("default"), ATTACKER_REACTION, d_reaction, d_rate)


__all__ = [
    "ATTACKER_REACTION",
    "EXPECTED_RANGES",
    "FIT_PARAMETERS",
    "REACH",
    "STOCK_SETTINGS",
    "FitInputs",
    "Places",
    "StockDefenderFactory",
    "StockParams",
    "StockSettings",
    "StockState",
    "StockTables",
    "aim_offset",
    "first_shot_delay",
    "fit_inputs",
    "named_areas",
    "reached_areas",
    "stock_defenders",
    "stock_params",
    "stock_policies",
    "stock_state",
    "stock_tables",
]
