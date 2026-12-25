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
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.model.nav import HidingSpotFlag
from mapgen.sim import (
    botpath,
    bullet_damage,
    bullet_hits,
    fireperception,
    level0recoil,
    live_classes,
    mapkeys,
    server_settings,
    sightfield,
    silhouettes,
    throwtimes,
)
from mapgen.sim.climbs import stock_bot_policy
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ALL_KINDS, DANGERS, FIRE, FLASH, FRAG, INCENDIARY, LAUNCHER, SMOKE
from mapgen.sim.grenadeenv import STOCK_PRESS_SECONDS
from mapgen.sim.guns import BOT_DRAW_RATE, BOT_PRIME_RATE
from mapgen.sim.hullfield import GRAVITY
from mapgen.sim.jaxbatch import STAND_EYE_HEIGHT, JaxPolicies, JaxTeam
from mapgen.sim.jaxguns import DRAW_SECONDS
from mapgen.sim.jaxmotor import (
    HEAD_TICKS,
    PRONE_EYE_HEIGHT,
    SIGHTED_CROUCH_EYE_HEIGHT,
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
from mapgen.sim.level0guns import launcher_values
from mapgen.sim.limits import KNOWN_SECONDS, MIN_REACTION
from mapgen.sim.map import SimArea, SimMap, SimZone
from mapgen.sim.mapshare import filled_up
from mapgen.sim.policy import (
    STANCES,
    VIEW_AHEAD,
    Policy,
    StageState,
    StockFacts,
    TeamObservations,
    TeamOrders,
    new_lives,
)
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import EngagementParams
from mapgen.sim.stepperception import LOOK_STEPS, STEP_EVERY, told_steps

# When a stock bot begins to sprint, and when it stops (static reads of the server library). It begins while the end of
# its path is farther than `HURRY_OVER` in a straight line (`CINSBotActionCheckpoint::ShouldHurry`). A bot that
# investigates begins with more than `HURRY_PATH` units of path left, and never with less than `CALM_PATH`
# (`CINSBotInvestigate::ShouldHurry`). A bot that retakes the point begins at any distance until it sees its hiding
# spot (`CINSBotCaptureCP::ShouldHurry`). A sprint goes on when these rules no longer ask for it, because
# `CINSBotBody::UpdatePosture` sets no other posture then. It ends with an attack, a reload, the crouch at a hiding spot
# and the start of a walk that is a movement request: to a place to investigate, a spot of the point or a lost enemy.
# Such a walk also sets the run again now and then on its way (`CINSBotLocomotion::AdjustPosture`), which a bot that
# still asks for the sprint ignores; the walk to a guard's place never does.
HURRY_OVER: Final = 1400.0
HURRY_PATH: Final = 1440.0
CALM_PATH: Final = 180.0
# Seconds from one such moment to the next. The path is followed every 4th tick (`ins_bot_path_update_interval` 0.05).
# The moment comes when a timer of 33 ticks ends on such a tick; else the timer starts again with 65 ticks. So it takes
# 33 + 3 x 65 ticks of 1/64 s.
RUN_AGAIN: Final = 228.0 / 64.0
# At the same moment a walk to a place to investigate, and no other one, sets a low posture for a bot that is excited or
# suppressed (`CINSBotLocomotion::GetDesiredPostureForRequest`, movement type 2): a crouch above the arousal `LOW_OVER`,
# or while it is suppressed, and prone from `PRONE_FROM` on. The posture stays as a sprint does.
LOW_OVER: Final = 5
PRONE_FROM: Final = 8
# What a bot does about the silhouette of an enemy it catches sight of (`CINSBotTacticalMonitor::CheckPosture` and
# `CINSBotVision::GetSilhouetteType`). It asks at most once in `SILHOUETTE_EVERY` seconds, and only while it stands and
# does not hurry (here: does not sprint). From an area with more light than `LIGHT_MEDIUM`, an enemy within
# `SILHOUETTE_CLOSE` that stands in less than `LIGHT_LOW` and moves at most `STILL_SPEED` is a dark one. For that the
# bot goes down for the seconds of `DARK_PRONE` where `idle_draw` for slots of a second is above `DARK_PRONE_OVER` (41%
# of the seconds) and crouches for those of `DARK_CROUCH` in the others. No attack's posture replaces this one before
# its time is over. The postures for every other silhouette have a lower priority than an attack's, which replaces them
# at once, so they are not played.
SILHOUETTE_EVERY: Final = 10.0
SILHOUETTE_CLOSE: Final = 1200.0
LIGHT_LOW: Final = 0.4
LIGHT_MEDIUM: Final = 0.7
STILL_SPEED: Final = 50.0
DARK_PRONE_OVER: Final = 0.8
DARK_PRONE: Final = (5.0, 10.0)
DARK_CROUCH: Final = (5.0, 8.0)
# Units (x-y) from the objective within which a stock bot follows an attacker or a sound.
REACH: Final = 4000.0
# Seconds without news after which a bot forgets an enemy.
FORGET: Final = KNOWN_SECONDS
# A fight goes after its enemy as soon as an attack, a chase or the fire at a lost place ends, if the bot saw that enemy
# less than `CHASE_RECENT` seconds ago (`CINSBotCombat::OnResume`). For an enemy that it took on without a line to them
# it waits this long first, at the difficulties 0 and 1 (3 s at 2 and 2 s at 3; `CINSBotCombat::OnStart` and
# `CINSBotCombat::UpdateInternalInfo`).
CHASE_AFTER: Final = 5.0
CHASE_RECENT: Final = 15.0
# Seconds without sight of its enemy after which a bot counts as calm.
CALM: Final = 3.0
# With less than this share of its magazine left a bot leaves the fight to reload (`CINSBotAttack::Update`).
LOW_ROUNDS: Final = 0.1
# With no enemy in sight a fighting bot with less than this share leaves to reload already, in cover where it stands or
# after a retreat that goes to no hiding spot (`CINSBotCombat::Update`).
UNSEEN_LOW_ROUNDS: Final = 0.15
# A bot suppressed above `DROPS_FIRE_FROM` of 100 lets go of a decision to fire at random
# (`CINSNextBot::FireWeaponAtEnemy`). It keeps it with a chance between two ends, at the difficulties 0 and 3: the low
# one is `DROP_LOW[0]` less the suppression as a share of 1, the high one `DROP_HIGH[0]` less it, and above the
# suppression `DROP_LOW[1]` and `DROP_HIGH[1]` the two are `DROP_LOW[2]` and `DROP_HIGH[2]`. The factor of the
# difficulty 0 to 3 (`DROP_FACTORS`) scales both.
DROPS_FIRE_FROM: Final = 15.0
DROP_LOW: Final = (0.5, 0.3, 0.2)
DROP_HIGH: Final = (1.6, 0.9, 0.7)
DROP_FACTORS: Final = (0.75, 1.0, 1.25, 1.5)
# A bot that lost the enemy of its fight fires at the place where it last knew them for a time drawn from
# `SUPPRESS_SECONDS`, unless the worst enemy in its sight (`_menace`) has been there for longer than `SUPPRESS_BREAK`
# (`CINSBotCombat::Update`, `CINSNextBot::ShouldSuppressThreat`,
# `CINSBotSuppressTarget`). It knew the enemy for `SUPPRESS_KNOWN` before that. In the first `CALM` seconds it does so
# only beyond the hip-fire range of its gun. Its aim swings around the place: units and radians a second to the side and
# up, and `SWING_NOISE` units at random. It fires while it points within `SUPPRESS_WIDE` units of there.
SUPPRESS_SECONDS: Final = (3.0, 6.0)
SUPPRESS_BREAK: Final = 1.0
SUPPRESS_KNOWN: Final = 1.0
SUPPRESS_WIDE: Final = 15.0
LAST_ROUNDS: Final = 0.2
SWING: Final = ((32.0, 3.5), (16.0, 0.75))
SWING_NOISE: Final = 5.0
# Grenades (`CINSBotCombat::Update`, `CINSBotTacticalMonitor::Update`, `CINSBotThrowGrenade`). A bot that lost its enemy
# this many seconds ago names the place to its whole team. The name lasts `NAMED_FOR` seconds and covers `NAMED_RADIUS`
# units, for a frag, a flash or fire; an enemy who sprints right then is not named. In a counterattack places are named
# every `POINT_FOR` seconds (`CINSNextBotManager::GenerateCPGrenadeTargets`): for smoke in the areas around the point,
# `AROUND_RADIUS` units wide, and then for frags and fire in the point itself, `POINT_RADIUS` units wide. No place is
# named that overlaps a named one.
NAME_AFTER: Final = 3.0
NAMED_FOR: Final = 10.0
NAMED_RADIUS: Final = 100.0
POINT_FOR: Final = 40.0
AROUND_RADIUS: Final = 250.0
POINT_RADIUS: Final = 220.0
# A bot that a living player kills names the place of its killer like that of a lost enemy when its team lost others in
# its area shortly before (`CINSNextBot::Event_Killed`): each death there adds `DEATH_ADDS` to the number of the area,
# up to 1, which falls by `DEATH_FALLS` a second. Over the first of `DEATH_NAMES` the place is for smoke, over the
# second for what a lost enemy's place is for.
DEATH_ADDS: Final = 0.7
DEATH_FALLS: Final = 0.04
DEATH_NAMES: Final = (0.6, 0.3)
# A bot looks every `THINK_EVERY` seconds, in a fight and out of one, for a named place to throw at, and if it finds
# none for a target of its rocket. With an enemy that it saw in the last `CALM` seconds it throws only when that enemy
# is more than `THROW_FROM` units away and does not aim at it: the cosine between the enemy's view and the line to the
# bot is at most `AIMS_AT`. The place is at most `THROW_RANGE` units plus its radius away, and no living teammate is
# within its radius and `MATE_MARGIN` units.
THINK_EVERY: Final = (1.0, 4.0)
THROW_FROM: Final = 240.0
AIMS_AT: Final = 0.8
THROW_RANGE: Final = 900.0
MATE_MARGIN: Final = 32.0
# It tries the places from the oldest on, and at each the middle, then `TOSS_WAYS` directions, in each the points at
# half of the radius and at all of it, `TOSS_RISE` units over the place; what stands between the middle and a point
# ends the direction (`CINSBotThrowGrenade::CanIThrowGrenade`). It throws at the first point that the low or else the
# high arc reaches, with the speed and the gravity that the code of the aim has, whatever the grenade
# (`AimForGrenadeToss`). The first thing on the arc, a wall, a fence, the floor or any player, must be within
# `TOSS_NEAR` units of the point (`TraceTrajectory`). A player is `TOSS_BODY` units wide to each side with the box of
# that trace. The simulator tests `TOSSES` bots a decision with one place each, those first that look longest, with
# `TOSS_SAMPLES` samples on a low and a high arc and `TOSS_RIM` on a direction.
TOSS_WAYS: Final = 12
TOSS_RISE: Final = 12.0
TOSS_SPEED: Final = 1000.0
TOSS_FALL: Final = 0.85 * GRAVITY
TOSS_NEAR: Final = 45.0
TOSS_BODY: Final = 19.0
# How high the top of a player is over its eye.
OVER_EYE: Final = 8.0
# The arc is followed past its point for so many times `TOSS_NEAR` units at the speed of the throw.
TOSS_TAIL: Final = 1.5
TOSSES: Final = 2
TOSS_SAMPLES: Final = (192, 384)
TOSS_RIM: Final = 32
# A bot that crouches at its firing position looks for a throw every `COVER_LOOKS` seconds, whatever its enemy does, and
# as it goes from there to reload it names the place of its enemy like that of a lost one (`CINSBotAttackFromCover`).
COVER_LOOKS: Final = 0.5
# After it began a throw or a rocket a bot begins no other of the two for `THROW_AGAIN` seconds. It begins no walk or
# retreat, does not reload and holds its fire until the grenade left (`_throw_seconds`); then it goes on with what it
# did. It presses the button for 0.85 s, so it never cooks a grenade.
THROW_AGAIN: Final = 3.0
# With less than `LOW_ROUNDS` of its magazine left a fighting bot goes to reload in cover, for at most `COVER_FOR` s
# (`CINSBotAttack::Update`, `CINSBotCombat::Update`, `CINSBotRetreatToCover`). The game lists the hiding spots within
# `COVER_SEARCH` units, area by area from the bot on until it holds more than `COVER_LISTED`, and sorts them with the
# farthest first (`CINSNextBot::UpdateCover`, `SortBotCoverSpots`). Cover is the first of at most `COVER_TRIES` that is
# not farther away than the enemy, and stays so for `SPOT_KEPT` seconds (`GetHidingCover`). Whether the enemy sees it
# does not count: the test for that (`INSBotSafeCoverTest::Inspect`) compares the spot with "no spot" the wrong way
# round and finds every spot safe.
COVER_FOR: Final = 15.0
COVER_SEARCH: Final = 2000.0
COVER_TRIES: Final = 20
COVER_LISTED: Final = 50
# An attack (`CINSBotAttack` and what it contains, by the class of the gun). As it begins, a bot chooses once: a firing
# position (`CINSNextBot::GetAttackCover`), else an advance when the enemy is beyond the desired range of its gun, else
# the place where it stands. A sharpshooter doesn't begin with an advance. A firing position is the farthest
# listed nav hiding spot, of the first `COVER_TRIES` from the farthest on that lie ahead of the bot, that has cover
# towards the enemy, is nearer than the enemy, lies within 45 degrees of the direction to the enemy, has no player
# within `SPOT_FREE` units and a clear line of fire.
ATTACK_CONE: Final = 0.70710677
SPOT_FREE: Final = 50.0
SPOT_AHEAD: Final = 8.0
# The table holds this many areas around each one, so that enough of them lie ahead.
COVER_NEAR: Final = 64
# A hiding spot has cover in a direction when something solid stands within these units (x, y) of a crouched eye there
# (`HidingSpot::SetCoverFlags`, `TestCoverDirection`; `cover_direction` says which one counts for a point).
COVER_EYE: Final = 37.0
COVER_WAYS: Final = {
    0x01: (0.0, -48.0),
    0x02: (24.0, -24.0),
    0x04: (48.0, 0.0),
    0x08: (24.0, 24.0),
    0x10: (0.0, 48.0),
    0x20: (-24.0, 24.0),
    0x40: (-48.0, 0.0),
    0x80: (-24.0, -24.0),
}
# A walk is a request to the bot's legs, not a part of the action that asked for it. The one under way does not expire
# (`CINSBotLocomotion::UpdateMovement`): the bot walks on to its place when that action ends, and while it fires at the
# place of a lost enemy (`CINSBotSuppressTarget` asks for no walk and ends none) or waits in its fight. It ends where it
# leads, with a request of the same or a higher rank, and as an attack in place, a retreat, a reload or a rocket begins
# (`ClearMovementRequests`). Nothing else ends it: no throw, no flash, no sound and no callout. A guard and a bot on its
# way to a hiding spot of the point follow a path of their own (`CINSBotGuardCP`, `CINSBotGuardDefensive`), which stops
# with the action. The ranks: on the way to cover, to a place it investigates, and any other walk.
WALK_COVER, WALK_LOOK, WALK_TASK = 7, 5, 3
# The legs find the path to a new place only in the bot's turn: each bot has one every `PATH_EVERY` seconds, and the
# turns of all bots are `PATH_EVERY / (bots + 1)` seconds apart (`CINSBotLocomotion::UpdateMovement`). Until then the
# bot goes on with the walk under way, or stands.
PATH_EVERY: Final = 2.2
# On the way there it sprints without firing beyond the desired range or without its enemy in sight, and else runs and
# fires; `WAY_STANDS` seconds without a step end that (`CINSBotAttackIntoCover`). There it crouches, first for
# `COVER_FIRST` seconds, then it changes between standing and crouching after the seconds of `COVER_POSTURE`; it stands
# up only with a clear line and not under suppression, and `COVER_LOW` seconds in one crouch end the attack from cover
# (`CINSBotAttackFromCover`).
WAY_STANDS: Final = 2.0
COVER_FIRST: Final = 1.5
COVER_POSTURE: Final = (5.0, 10.0)
COVER_LOW: Final = 6.0
# An advance goes leg after leg towards the enemy, asked once in `LEG_EVERY` seconds, and ends within `LEG_ENDS` units
# (`CINSBotAttackAdvance`). A leg is as long as the desired range while the enemy is beyond it, and else the share of
# the distance that `mapgen.sim.fireperception.BOT_ATTACK_MOVES` holds.
LEG_EVERY: Final = 1.0
LEG_ENDS: Final = 180.0
# A bot attacks in place for the seconds of `IN_PLACE`; without its enemy in sight it advances, asked once in
# `PLACE_ASKS` seconds (`CINSBotAttackInPlace`). When that or an attack from cover is over, nothing of the attack fires
# or moves (`CINSBotAttackRifle::Update` does neither) until the attack ends: `ATTACK_IDLE` seconds after the last step,
# reload or second with a shot (`CINSBotAttack::Update`, `CINSNextBot::UpdateIdleStatus`). Then a new one begins.
IN_PLACE: Final = (8.0, 12.0)
PLACE_ASKS: Final = 0.5
ATTACK_IDLE: Final = 5.0
IDLE_FIRED: Final = 1.0
# A bot that lost its enemy walks to a firing position, or to a spot in any direction that would be one
# (`CINSBotCombat::Update`). In both cases it tries the same list as for cover, from the farthest spot on, and gets the
# one it found again for `SPOT_KEPT` seconds, whatever changed since (`CINSNextBot::GetAttackCover`).
SPOT_KEPT: Final = 5.0
# A bot runs from a grenade or a charge on the ground that comes into its view nearer than this share of its damage
# radius (`CINSBotTacticalMonitor::OnSight`, `IVision::UpdateKnownEntities`), to cover, for up to `COVER_FOR`.
FLEE_WITHIN: Final = 1.0
# The kinds a bot throws at a place where it lost an enemy. Which one it takes when it holds more is a choice.
LOST_KINDS: Final = (FRAG, FIRE, INCENDIARY, FLASH)
POINT_KINDS: Final = (FRAG, FIRE, INCENDIARY)
# The lists of named places, one place a bot in each: what goes there, the radius, the seconds.
NAMED: Final = (
    (LOST_KINDS, NAMED_RADIUS, NAMED_FOR),  # its lost enemy
    ((SMOKE,), NAMED_RADIUS, NAMED_FOR),  # its killer
    (LOST_KINDS, NAMED_RADIUS, NAMED_FOR),  # its killer
    ((SMOKE,), AROUND_RADIUS, POINT_FOR),  # around the point
    (POINT_KINDS, POINT_RADIUS, POINT_FOR),  # in the point
)
# The list of the areas around a point has room for this many, or for a power of two above it.
AROUND_PLACES: Final = 16
# How often the places of one moment are compared with each other: a place stays out only for one that is named.
NAMED_PASSES: Final = 3
# How long the voice line of a first sighting takes. The length of the lines is not read; this is a choice.
# A bot that knew an enemy or fought turns to who hit it within these units.
HIT_RANGE: Final = 1500.0
# Where the head of a bot turns when it sees no enemy: the handlers of `CINSBotTacticalMonitor`. The library also has
# `CINSNextBot::UpdateLookingAroundForEnemies`, a turn to an enemy lost a moment ago, but nothing in it calls that.
# A bot in an attack keeps its head on an enemy for this long after it lost them (`CINSBotAttack::Update`).
KEEPS_AIM: Final = 0.5
# Seconds of a look at who hit it, at an enemy's shot and at an enemy's footsteps, the last from this distance on.
LOOK_HIT: Final = 1.0
LOOK_SHOT: Final = 0.75
# A bot is in combat for this long after its own last shot (`CINSNextBot::IsInCombat`): sounds do not turn it then.
COMBAT_FOR: Final = 5.0
# A shot that a bot hears and does not see makes it go and look with this chance, from at most this far, and then not
# again for this long.
SHOT_CHANCE: Final = 0.67
SHOT_RANGE: Final = 1000.0
SHOT_WAIT: Final = 10.0
# The chance and the wait when the shooter stands in its view cone with a clear line, and with a clear line outside the
# cone while it has no other place to look at. They count at any distance the shot is heard from.
SHOT_SEEN: Final = (0.9, 5.0)
SHOT_OPEN: Final = (0.75, 5.0)
# Footsteps (`stepperception.told_steps`) are followed at most once in a whole number of seconds drawn from this.
STEP_WAIT: Final = (4, 7)
# The chance that a bot goes to where it noticed a teammate die.
DEATH_CHANCE: Final = 0.5
# The places a bot is to look at (`CINSNextBot::AddInvestigation`, `SortAndRemoveInvestigations`): at most `PLACES`, the
# highest rank first and the nearest of equal ranks. A new one in the area of a listed one or within `PLACE_APART` units
# of it does not count. One that is over `PLACE_FOR` seconds old or within `PLACE_DONE` units of the bot goes, but only
# when another one comes up or when the bot is through with one: until then it walks on to an old place. The ranks of an
# attacker in a counterattack, footsteps, a weapon light, a lost enemy, a dead teammate, a shot and the contested point:
PLACES: Final = 10
PLACE_APART: Final = 120.0
PLACE_FOR: Final = 10.0
PLACE_DONE: Final = 36.0
HUNT_RANK, STEP_RANK, LIGHT_RANK, LOST_RANK, DEATH_RANK, SHOT_RANK, POINT_RANK = 7, 6, 5, 4, 3, 2, 0
# Seconds at a hiding spot of the point, on guard at a spawn point, and until a guard answers a capture.
SPOT_WAIT: Final = (1.0, 5.0)
GUARD_SECONDS: Final = (5.0, 15.0)
LEAVE_GUARD: Final = (0.0, 8.0)
# The class whose bots hold a hiding spot (`CINSBotGuardDefensive`), and how many units of path around the areas of the
# point its spots lie, with no jump and no drop deeper than `SPOT_DROP`.
HOLDER: Final = "template_coop_sharpshooter"
SPOT_REACH: Final = 620.0
SPOT_DROP: Final = 100.0
# With attackers in the zone a holder thinks of leaving in the slots of this many seconds whose number
# (`idle_draw`) is under the share. It then draws a new time up to `LEAVE_GUARD` at each update and leaves when that one
# is over, so it leaves at a steady rate of one in 8 seconds.
HOLD_SLOT: Final = 8.0
HOLD_LEAVES: Final = 0.3
# In a counterattack the chance to go for an attacker grows from 0 at the first number of seconds to 1 at the second.
HUNT_FROM: Final = (20.0, 60.0)
# Aim (`CINSNextBot::ApplyAimPenalty`): the distance at which the far values of the settings hold, and how much larger
# the error is and how much longer it lasts for a target in a nav area without light. The larger of this error and
# `HEAD_ERROR` units counts, where the second is gone after the head was still for a second.
AIM_FAR: Final = 3500.0
HEAD_ERROR: Final = 50.0
# Fire (`CINSNextBot::FireWeaponAtEnemy`): the seconds the head must be still, at most the first and at least the last
# range, a straight line between them, and none nearer than `POINT_BLANK`.
STEADY: Final = ((500.0, 0.3), (3000.0, 0.75))
POINT_BLANK: Final = 150.0
# The bot fires while its view, the kick of its gun counted in, is near enough to the point it wants to aim at. That
# point has the aim error in it (`GetTargetPosition` applies it). Near enough is the width of the target times
# `TOLERANCE`, in units. A new enemy widens that (`CINSNextBot::GetAimToleranceBloat`, normal difficulty): up to
# `BLOAT_SEEN` seconds of sight in all, from `BLOAT` times down to one over `BLOAT_FADE` seconds of sight or of a still
# head, whichever is later, and only in part nearer than `BLOAT_RANGE`.
TARGET_WIDTH: Final = 32.0
TOLERANCE: Final = 2.0 / 3.0
BLOAT: Final = 1.5
BLOAT_SEEN: Final = 0.8
BLOAT_FADE: Final = (0.4, 1.2)
BLOAT_RANGE: Final = 700.0
# A bot whose attack delay is over raises its sights at a target beyond the hip range of its gun, for `SIGHTS_HOLD`
# seconds, once the target is within the angle of this cosine of its view. Farther away than this part of the longest
# range of its gun it does not fire without them, nearer it fires while they go up. A bot that attacks holds them up
# from the start (`CINSBotCombat::Update`, `CINSBotAttackRifle::Update`). A fight that has not decided yet, a retreat
# and a chase have them down but for this.
SIGHTS_HOLD: Final = 1.0
SIGHTS_LOOK: Final = 0.9
SIGHTS_PART: Final = 0.5
# The ranges of the attack delay of a bot whose gun nobody named.
RIFLE_RANGES: Final = fireperception.BOT_ATTACK_RANGES["rifle_controlled_fire"]
RIFLE_MOVES: Final = fireperception.BOT_ATTACK_MOVES["rifle_controlled_fire"]
# A bot fires at nobody who spawned less than this many seconds ago (`CINSNextBot::CanAttackTarget`, a constant of the
# game's code and no setting). It turns and aims as at any other. An attacker who is alive when a round begins spawned
# before the freeze, which is longer.
SPAWN_GRACE: Final = 10.0
# A bot that moves slower than this many units a second counts as still (`UTIL_IsMoving`).
STILL_UNDER: Final = 1.0
# The game kills a bot of its own that was idle this long where no living enemy can potentially see its area, and lets
# it respawn at once (`CINSBotMainAction::Update`, 0x743aa0).
IDLE_KILL: Final = 60.0
# An idle bot decides anew this often whether it guards a spawn point (`idle_draw`).
IDLE_SLOT: Final = 4.0
# A round begins at any time in the first hour after the server loaded the map (`server_clock`). The length is a choice
# of ours: every span of many slots gives the same shares. `CLOCK_SEED` keeps the draw apart from others of the key.
CLOCK_SPAN: Final = 3600.0
CLOCK_SEED: Final = 0x434C4B

# Rockets (`CINSBotTacticalMonitor::Update`, `CINSBotFireRPG`, with the game's settings `ins_bot_rpg_*`).
# When it looks for a throw (`THINK_EVERY`) and finds none, a bot with a launcher and an enemy that it saw in the last
# `CALM` seconds looks whether that enemy is farther away than `ROCKET_NEAREST` units, a number in the game's code, and
# than `StockSettings.rocket_from`, and whether at least `rocket_cluster` of them, each in the game for `ROCKET_GRACE`
# seconds (the game's default of `ins_bot_rpg_grace_time`), stand within `rocket_radius` units of that one. The game
# counts players that no bot sees.
ROCKET_NEAREST: Final = 1200.0
ROCKET_GRACE: Final = 20.0
# It stands, takes the launcher out and aims at the place that it chose as it began. It fires no sooner than
# `ROCKET_AIM` seconds after that, and gives up at once when it can't see the place then, or after `ROCKET_LIMIT`.
# Nobody asks for a teammate in the way. It holds its fire for `ROCKET_AFTER` seconds after the shot.
ROCKET_AIM: Final = 0.5
ROCKET_LIMIT: Final = 4.0
ROCKET_AFTER: Final = 0.75

_CROUCH, _PRONE = STANCES.index("crouch"), STANCES.index("prone")
# How a bot that attacks in place holds itself: the shares of `STANCES` at two distances to its target, a straight line
# between them and the nearer one outside. Shares measured, cause unknown: the posture of most rounds in the first
# attacks of 37 calm bots. The bot draws again `POSTURE_AGAIN` times a second on average. That rate gives as many
# attacks with more than one posture as the game had (24 of 41), in those under 5 s as in the longer ones. At
# suppression 50 14 of 18 bots crouched, at 100 none; the level between where a bot stands up is a choice.
POSTURES: Final = ((300.0, (1.0 / 20.0, 12.0 / 20.0, 7.0 / 20.0)), (1000.0, (1.0 / 17.0, 13.0 / 17.0, 3.0 / 17.0)))
POSTURE_AGAIN: Final = 0.41
STANDS_FROM: Final = 75.0
# The bone the game's bots aim at: how far it is to the left of the target's feet, behind them and above them, as its
# body faces, standing, crouched and prone (`bullet_hits.STANCES`). Measured on a player with a rifle whose body and
# eyes faced the same way. Nobody measured the side and the depth of a prone player's. The standing height is that
# of the bullets' own directions at a standing player with a rifle, from seven distances and eye heights of the bot
# (46.6 to 47.0, median 46.75).
BONE: Final = ((4.0, 8.7, 46.75), (13.1, 11.7, 21.6), (0.0, 0.0, 6.4))
# The eye above the feet of a stock bot by its stance (`bullet_hits.STANCES`): it attacks with its sights up.
EYES: Final = (STAND_EYE_HEIGHT, SIGHTED_CROUCH_EYE_HEIGHT, PRONE_EYE_HEIGHT)
# The height of the middle of the target's hull in the same stances: the aim error points from there to the bone.
HULL_MIDDLE: Final = (36.0, 18.0, 12.0)
# The part of the vertical distance that counts for that direction.
HULL_UP: Final = 0.5
# Their `aim_error` starts from the target's centre line (`bullet_hits.CENTRE_LINE`), at the height of this group.
GUT: Final = bullet_damage.HIT_GROUPS.index("stomach")
_SLACK = 1e-3
# A head that turns faster than this, in degrees a second to the side or up, is not still
# (`nb_head_aim_steady_max_rate`, `PlayerBody::Upkeep`): the aim is `HEAD_ERROR` off again.
HEAD_STILL: Final = 100.0
# The head follows the point the bot wants to aim at. After each `StockSettings.tracking` seconds, times a draw between
# these two, it gets the speed that takes it there in `tracking` seconds. A new target leaves the point, a place in the
# world, and the time of the next correction as they are (`PlayerBody::AimHeadTowards` with an entity): the head first
# swings to where the bot looked before, wherever that lies, and glides from there. After a draw above 1 it goes past
# the target. A sound, who hit it and the place of a lost enemy it looks at without that lag: with a place, the function
# sets the point itself.
HEAD_RENEWS: Final = (0.8, 1.2)
# The attack asks for that look at its enemy again and again (`CINSBotAttack::Update`), and each look lasts `LOOK_LASTS`
# seconds. A new look at the same enemy is refused until the head has been still for `LOOK_SETTLES`
# (`PlayerBody::AimHeadTowards`, `nb_head_aim_settle_duration`). A head that was once on its point stops where it is
# when its look ends (`PlayerBody::Upkeep`), and so does the point, until a look is granted again. The attack asks every
# 0.25 s, but a bot thinks only every 6th tick (`nb_update_frequency`), so it is every 18th.
LOOK_LASTS: Final = 0.3
LOOK_SETTLES: Final = 0.3
LOOK_ASKED: Final = 18.0 / 64.0
# A bot that has stood still looks whether it faces a wall (`CINSBotBody::CheckBadViewTarget`): slower than
# `VIEW_STILL` units a second (`CINSBotLocomotion::Update`) for more than `VIEW_STOOD` seconds, and at most every
# `VIEW_AGAIN` seconds; a reload that begins asks at once. A wall is something within `VIEW_AHEAD` units of its eye
# along its view. A view that rises or falls by more than that over `VIEW_PITCH` units counts as one without a ray. It
# then looks for `VIEW_LOOK` seconds at a point `VIEW_FAR` units away at the yaw `VIEW_YAW`, `VIEW_UP` units above its
# eye. The game traces 16 directions to find the longest one and never keeps the length of the best, so it takes the
# last, which is the same for every bot.
VIEW_STILL: Final = 5.0
VIEW_STOOD: Final = 2.0
VIEW_AGAIN: Final = 10.0
VIEW_PITCH: Final = 300.0
VIEW_YAW: Final = 15 * 22.5
VIEW_FAR: Final = 1000.0
VIEW_UP: Final = 38.0
VIEW_LOOK: Final = 1.0
# The cosine of the angle to its point below which a head counts as on it.
LOOK_ON: Final = 0.98
# A bot in a fight whose arousal is at least `SCARED` goes to cover instead of attacking (`CINSBotCombat::Update`). What
# runs above the fight goes on: an attack, a chase (`CINSBotPursue::Update`), the fire at a lost enemy's place. On the
# way it looks at an enemy that it sees, with a longer look, and only in that moment does it decide whether it fires. A
# timer of 0.25 s holds both, so with a think every 6th tick it is every 18th tick again
# (`CINSBotRetreatToCover::Update`). A bot that attacks decides in each of its updates (`CINSBotAttackInPlace::Update`).
SCARED: Final = 8.0
SCARED_LOOK_LASTS: Final = 1.0
# Without cover it runs away for at most `RETREAT_FOR` seconds, looks at nobody and fires no round
# (`CINSBotRetreat::Update`). It goes to the nav area farthest from its enemy among those it can walk to that lie within
# `RETREAT_LENGTH` units of it (`CINSRetreatPathBuilder::ComputePath`; `bot_loco_path_max_retreat_length`, the game's
# default, which our servers leave alone). The farthest of a set of points from any place is the one that lies outermost
# in some direction, so the table holds the outermost area in each of `RETREAT_WAYS` directions.
RETREAT_FOR: Final = 5.0
RETREAT_LENGTH: Final = 420.0
RETREAT_WAYS: Final = 16
# The head turns at most this many degrees a second in a fight and out of one, times the factor of its arousal
# (`CINSBotBody::GetMaxHeadAngularVelocity` at normal difficulty; `mapgen.sim.jaxmotor.bot_head_limit`). In the game's
# runs it turned 23.0 degrees in each of up to six server ticks in a row: 920 times our servers' 1.6.
HEAD_SPEED: Final = (920.0, 800.0)
# From the start of a throw or a rocket until it presses the button it turns this many times as fast, with a rocket for
# at most `ROCKET_TURN_FOR` seconds (`CINSBotThrowGrenade::OnStart`, `CINSBotFireRPG::OnStart`).
ACTION_TURN: Final = 10.0
ROCKET_TURN_FOR: Final = 3.0
# A bot that walks looks at the point of its path this many units ahead. A new life starts with the point at the origin
# of the map (`PlayerBody::Reset`).
LOOK_AHEAD: Final = 240.0
# Arousal (`CINSBotBody::UpdateArousal`, `GetArousalFalloff`): a level of each bot, from 0, that changes once in
# `AROUSAL_EVERY` seconds. The first cause that holds counts: it is suppressed above `SUPPRESSED`, it fired in the last
# `FIRED_LATELY` seconds, it fights or fired in the last `IN_COMBAT` seconds. The level rises by the cause's step while
# its whole part is below the cause's highest level, and stays there. Without a cause it falls. Up to `AROUSAL_MIDDLE`
# the settings `*_calm` and `*_middle` hold the ends of a straight line, and `*_middle` and `*_high` from there to
# twice that level.
AROUSAL_EVERY: Final = 1.0
SUPPRESSED: Final = 35.0
FIRED_LATELY: Final = 1.0
IN_COMBAT: Final = 5.0
AROUSAL_SUPPRESSED: Final = 0.5
AROUSAL_FIRE: Final = 0.5
AROUSAL_COMBAT: Final = 0.25
AROUSAL_FALLS: Final = 0.25
AROUSAL_MIDDLE: Final = 5.0
# A crouched bot that fights stands up for one tick every `RISE_EVERY` seconds, and its eye rises by `RISE` units
# (measured on the game's held bots at 300 units). Near enough to the target its head then no longer counts as still.
# The engine judges by one of its own ticks of `ENGINE_TICK` seconds.
RISE_EVERY: Final = 2.11
RISE: Final = 16.0
ENGINE_TICK: Final = 1.0 / 64.0
# What a bot does: nothing, guard a spawn point, look at a place, go round the hiding spots of the point in a
# counterattack, fight, hold a hiding spot around the point.
IDLE, GUARD, LOOK, RETAKE, COMBAT, HOLD = range(6)
# From the sight of an enemy to an attack (`mapgen.sim.jaxstock._engage`). A bot thinks every `THINK` seconds
# (`nb_update_frequency`), so a timer of the game ends with the first think after it. Its eyes choose the worst of the
# enemies that it knows every `THREAT_EVERY` (`CINSBotVision::Update`, 0.25 s; `_menace`). Its fight asks every
# `FIGHT_ASKS` whether it sees the enemy it fights, and begins the attack then (`CINSBotCombat::Update`, 0.2 s). It
# exchanges that enemy at most every `FOE_EVERY` (`CINSBotCombat::UpdateInternalInfo`, 1 s; `_exchanges`): for a line
# that was closed, for one that fires at it while its own enemy does not, beyond `FOE_FAR`, or `FOE_STALE` after the
# last time. A chase asks in its first think and then every `CHASE_ASKS` (`CINSBotPursue::Update`, 1 s).
THINK: Final = 6.0 * ENGINE_TICK
# How bad an enemy is, seen or not (`CINSThreatAssessment::Inspect`, `CINSBotVision::GetAssessmentScore`): up to
# `MENACE_NEAR` points for being nearer than `MENACE_WITHIN` units, up to `MENACE_RANGE` for a distance near the desired
# one of its gun, and a danger of at most `MENACE_MOST`: `MENACE_FIRES` for one that fires at the bot (it faces the
# bot's side and fired in the last `MENACE_SHOT` seconds), and `MENACE_STEP` each for being nearer than three quarters
# of `MENACE_WITHIN` (farther: as much less), for facing the bot's side, for a line to it, for being in view, and for
# more than `MENACE_FITS` points for the distance. The danger counts once more for each of these parts: twice for the
# fire and 1.25 times for the line. The game asks for a third part, by a byte that it never sets: it is not played.
MENACE_NEAR: Final = 100.0
MENACE_WITHIN: Final = 1500.0
MENACE_RANGE: Final = 5.0
MENACE_FITS: Final = 4.0
MENACE_MOST: Final = 10.0
MENACE_FIRES: Final = 5.0
MENACE_SHOT: Final = 1.0
MENACE_STEP: Final = 2.0
MENACE_SHARES: Final = (2.0, 1.25)
THREAT_EVERY: Final = 18.0 * ENGINE_TICK
FIGHT_ASKS: Final = 18.0 * ENGINE_TICK
FOE_EVERY: Final = 66.0 * ENGINE_TICK
CHASE_ASKS: Final = 66.0 * ENGINE_TICK
FOE_FAR: Final = 1500.0
FOE_STALE: Final = 5.0
# A fight that asks and does not see its enemy turns the head to them for `FIGHT_TURNS` seconds if the line was open
# when it last looked at that enemy, and chases one that it has known for less than `JUST_KNOWN` seconds
# (`CINSBotCombat::Update`).
FIGHT_TURNS: Final = 0.6
JUST_KNOWN: Final = 1.0
# Columns 9 and 10 of the draws are free.
_DRAWS = 11
# The kind of path of each of them (`CINSBotLocomotion::UpdateMovement`, `CINSBotGuardCP::Update`,
# `CINSBotGuardDefensive::Update`): a chase and the walk to a place are movement types 2 and 9, that to a spot of the
# point and to cover 6.
_ROUTES: Final = (botpath.NO_PATH, botpath.DEFAULT, botpath.SAFEST, botpath.FASTEST, botpath.SAFEST, botpath.HELD)


class StockSettings(NamedTuple):
    """The numbers of the stock-defender policy that a server sets (console variables), or arrays of them."""

    aim_near: Any  # units: how far off the first aim is at a target at no distance ...
    aim_far: Any  # ... and at `AIM_FAR` units; a straight line through both
    settle_near: Any  # seconds in sight after which that error is gone, at no distance ...
    settle_far: Any  # ... and at `AIM_FAR` units
    tracking: Any  # seconds in which its head comes to where it wants to aim
    recognise: Any  # seconds until it recognises a target it sees
    attack_delay: Any  # seconds from then to its first shot, times the factor of the range:
    delay_hip: Any  # up to the longest range of a shot from the hip
    delay_desired: Any  # up to the desired range
    delay_max: Any  # up to the longest range
    delay_out: Any  # beyond
    burst_min: Any  # seconds it holds the trigger, a draw between the two
    burst_max: Any
    silenced: Any  # the part of a gun's hearing radius that a silencer leaves
    death_radius: Any  # units within which it notices a teammate die unseen
    suppress_seen: Any  # seconds it must have seen an enemy in all to fire at the place where it lost them
    suppress_for: Any  # seconds after the loss in which it begins to
    tracking_calm: Any  # the factor of `tracking` of a bot at arousal 0 ...
    tracking_middle: Any  # ... at `AROUSAL_MIDDLE` ...
    tracking_high: Any  # ... and at twice that
    recognise_calm: Any  # the same for `recognise`
    recognise_middle: Any
    recognise_high: Any
    turn_calm: Any  # the same for how fast it turns its head (`HEAD_SPEED`)
    turn_middle: Any
    turn_high: Any
    arousal_combat: Any  # the highest arousal that a fight alone gives ...
    arousal_fire: Any  # ... that its own fire gives
    arousal_suppressed: Any  # ... and that suppression gives
    view_kick: Any  # the part of the pitch of its view kick that it gets
    dark_amount: Any  # the factor on the aim error for a target in a nav area without light ...
    dark_time: Any  # ... and on how long the error lasts
    rocket_from: Any  # units: a rocket goes only at an enemy farther away than this and `ROCKET_NEAREST` ...
    rocket_cluster: Any  # ... with this many enemies ...
    rocket_radius: Any  # ... within these units of it
    dark_near: Any  # units within which an enemy can be a dark silhouette (`_dark_silhouette`) ...
    light_low: Any  # ... that stands in less than this light ...
    light_medium: Any  # ... seen from an area with more than this
    turn_fight: Any  # degrees a second it turns its head while it fights ...
    turn_idle: Any  # ... and else
    look_ahead: Any  # units ahead on its path at which a walking bot looks
    newthreat: Any  # seconds of sight in all while a new enemy widens its aim tolerance
    # The steps of the arousal of one second, as the game holds them: below 0 rises it.
    falloff_suppressed: Any  # while it is suppressed, and while it fired lately
    falloff_combat: Any  # in a fight
    falloff_default: Any  # without a cause
    difficulty: Any  # 0 easy, 1 normal, 2 hard, 3 impossible


# The game's default of each setting (server library).
_GAME_DEFAULTS: Final[dict[str, float]] = {
    "aim_near": 50.0,
    "aim_far": 120.0,
    "settle_near": 0.85,
    "settle_far": 9.0,
    "tracking": 0.45,
    "recognise": 0.08,
    "attack_delay": 1.0,
    "delay_hip": 0.07,
    "delay_desired": 0.26,
    "delay_max": 1.1,
    "delay_out": 1.8,
    "burst_min": 0.2,
    "burst_max": 0.8,
    "silenced": 0.35,
    "death_radius": 100.0,
    "suppress_seen": 1.0,
    "suppress_for": 2.0,
    "tracking_calm": 1.25,
    "tracking_middle": 1.0,
    "tracking_high": 1.0,
    "recognise_calm": 1.0,
    "recognise_middle": 0.9,
    "recognise_high": 1.3,
    "turn_calm": 0.85,
    "turn_middle": 1.0,
    "turn_high": 1.1,
    "arousal_combat": 5.0,
    "arousal_fire": 5.0,
    "arousal_suppressed": 7.0,
    "view_kick": level0recoil.BOT_VIEW_KICK[0],
    "dark_amount": 1.4,
    "dark_time": 1.6,
    "rocket_from": 512.0,
    "rocket_cluster": 2.0,
    "rocket_radius": 460.0,
    "dark_near": SILHOUETTE_CLOSE,
    "light_low": LIGHT_LOW,
    "light_medium": LIGHT_MEDIUM,
    "turn_fight": HEAD_SPEED[0],
    "turn_idle": HEAD_SPEED[1],
    "look_ahead": LOOK_AHEAD,
    "newthreat": BLOAT_SEEN,
    "falloff_suppressed": -AROUSAL_SUPPRESSED,
    "falloff_combat": -AROUSAL_COMBAT,
    "falloff_default": AROUSAL_FALLS,
    "difficulty": 1.0,
}
# The game's name of each setting.
STOCK_CVARS: Final[dict[str, str]] = {
    "aim_near": "bot_attack_aimpenalty_amt_close",
    "aim_far": "bot_attack_aimpenalty_amt_far",
    "settle_near": "bot_attack_aimpenalty_time_close",
    "settle_far": "bot_attack_aimpenalty_time_far",
    "tracking": "bot_aim_aimtracking_base",
    "recognise": "bot_vis_recognizetime_base",
    "attack_delay": "bot_attackdelay_base",
    "delay_hip": "bot_attackdelay_frac_hipfirerange",
    "delay_desired": "bot_attackdelay_frac_desiredrange",
    "delay_max": "bot_attackdelay_frac_maxrange",
    "delay_out": "bot_attackdelay_frac_outofrange",
    "burst_min": "bot_attack_burst_mintime",
    "burst_max": "bot_attack_burst_maxtime",
    "silenced": "bot_hearing_silenced_weapon_sound_reduction",
    "suppress_seen": "ins_bot_suppress_visible_requirement",
    "suppress_for": "ins_bot_suppressing_fire_duration",
    "death_radius": "ins_bot_friendly_death_hearing_distance",
    "tracking_calm": "ins_bot_arousal_frac_aimtracking_min",
    "tracking_middle": "ins_bot_arousal_frac_aimtracking_med",
    "tracking_high": "ins_bot_arousal_frac_aimtracking_max",
    "recognise_calm": "ins_bot_arousal_frac_recognizetime_min",
    "recognise_middle": "ins_bot_arousal_frac_recognizetime_med",
    "recognise_high": "ins_bot_arousal_frac_recognizetime_max",
    "turn_calm": "ins_bot_arousal_frac_angularvelocity_min",
    "turn_middle": "ins_bot_arousal_frac_angularvelocity_med",
    "turn_high": "ins_bot_arousal_frac_angularvelocity_max",
    "arousal_combat": "ins_bot_arousal_combat_max",
    "arousal_fire": "ins_bot_arousal_firing_max",
    "arousal_suppressed": "ins_bot_arousal_suppression_max",
    "view_kick": "bot_recoil_multiplier",
    "dark_amount": "bot_attack_aimpenalty_amt_frac_dark",
    "dark_time": "bot_attack_aimpenalty_time_frac_dark",
    "rocket_from": "ins_bot_rpg_minimum_firing_distance",
    "rocket_cluster": "ins_bot_rpg_minimum_player_cluster",
    "rocket_radius": "ins_bot_rpg_player_cluster_radius",
    "dark_near": "bot_silhouette_range_close",
    "light_low": "bot_silhouette_light_threshold_low",
    "light_medium": "bot_silhouette_light_threshold_medium",
    "turn_fight": "bot_aim_angularvelocity_base",
    "turn_idle": "bot_aim_angularvelocity_base_ooc",
    "look_ahead": "ins_bot_pathfollower_aimahead",
    "newthreat": "bot_attack_aimtolerance_newthreat_time",
    # The game registers this name twice, for suppression and for its own fire: both read the one value.
    "falloff_suppressed": "ins_bot_arousal_suppression_falloff",
    "falloff_combat": "ins_bot_arousal_combat_falloff",
    "falloff_default": "ins_bot_arousal_default_falloff",
    "difficulty": "ins_bot_difficulty",
}


# The factor of the bots' difficulty (`ins_bot_difficulty`) on a setting: the cvar of each level, without the level,
# and the game's defaults for easy (0), hard (2) and impossible (3). At normal (1) the game applies none.
_DIFFICULTY_FACTORS: Final[dict[str, tuple[str, tuple[float, float, float]]]] = {
    **dict.fromkeys(("aim_near", "aim_far"), ("bot_attack_aimpenalty_amt_frac", (1.5, 0.8, 0.6))),
    "recognise": ("bot_vis_recognizetime_frac", (2.0, 0.8, 0.6)),
    "tracking": ("bot_aim_aimtracking_frac", (1.25, 0.85, 0.75)),
    **dict.fromkeys(("turn_calm", "turn_middle", "turn_high"), ("bot_aim_angularvelocity_frac", (0.8, 1.1, 1.25))),
    "attack_delay": ("bot_attackdelay_frac_difficulty", (2.0, 0.8, 0.6)),
}
_LEVELS: Final[dict[int, tuple[int, str]]] = {0: (0, "easy"), 2: (1, "hard"), 3: (2, "impossible")}


def _difficulty(name: str, server: server_settings.ServerSettings) -> float:
    """The factor of the server's difficulty on the setting `name`."""
    level = int(server.number("ins_bot_difficulty", 1))
    if level not in _LEVELS or name not in _DIFFICULTY_FACTORS:
        return 1.0
    cvar, defaults = _DIFFICULTY_FACTORS[name]
    at, word = _LEVELS[level]
    return server.number(f"{cvar}_{word}", defaults[at])


def _owners(name: str, server: server_settings.ServerSettings) -> float:
    """The value of `name` on the owner's server `server`, the game's default when unset."""
    return _difficulty(name, server) * server.number(STOCK_CVARS[name], _GAME_DEFAULTS[name])


# Each setting's two ends: the game's default and the owner's server, which runs the game's own rules.
STOCK_SETTINGS: Final[dict[str, tuple[float, float]]] = {
    n: (d, _owners(n, server_settings.load())) for n, d in _GAME_DEFAULTS.items()
}
# The owner's server with its respawn plugin's layer (``betterbots.cfg``). Off unless asked for: the engine-check runs
# that measured the game's stock bot had these values.
PLUGIN_SETTINGS: Final[dict[str, float]] = {n: _owners(n, server_settings.load().with_plugin()) for n in _GAME_DEFAULTS}
SettingsChoice = Literal["default", "server", "drawn", "plugin"]


class StockParams(NamedTuple):
    """The range from which each round draws its `StockSettings`, as traced inputs; equal ends fix them."""

    low: StockSettings
    high: StockSettings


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


class Places(NamedTuple):
    """Nav areas to choose from in each stage S: their ids (S x C, -1 padded), and the running sum of their weights
    (S x C, infinite past the stage's last one) with its total (S, 0 for a stage with none)."""

    areas: Any
    running: Any
    total: Any

    def padded(self, pad: Callable[[Any, Any, Sequence[int]], Any]) -> Places:
        return Places(pad(self.areas, -1, (1,)), pad(self.running, np.inf, (1,)), self.total)


# Pads the axes of a table: table, fill, axes.
type Pad = Callable[[Any, Any, Sequence[int]], Any]


class StockTables(NamedTuple):
    """Per stage S: the areas of the hiding spots in the objective's zone, those of the hiding spots around it, the
    defenders' spawn areas, the zone's areas and the areas around the zone (`Places`), the objective's
    position (S x 3) and its nav-area rectangles (S x Z x 4: min x, min y, max x, max y; empty rows have min above
    max). `reach` (H) is every area within
    `REACH` of an objective that the stage's defender spawn reaches: a bot follows an attacker or a sound there and
    nowhere else. `ids` (V) and `centers` (V x 3) are all areas of the map, `floors` (V x 8) their rectangles (min x,
    min y, max x, max y) with the heights of the corners (min x and min y, max x and min y, max x and max y, min x and
    max y), `cover` (V x K) the areas with a hiding
    spot near each one, nearest first (-1 padded), `retreat` (V x `RETREAT_WAYS`) those within `RETREAT_LENGTH` of each
    one that lie outermost in each direction (-1 for none), `sees` (V x W) the rows of the map's visibility in packed
    bits, `throws` (V x W) the areas that a grenade thrown in each one can land in, which only a map without walls
    asks, `spot_counts` (V) how many hiding
    spots each area has and `covers` (V) the directions in which one of them has cover (`COVER_WAYS`), all in the order
    of `ids`."""

    spots: Places
    holds: Places
    guards: Places
    zone_areas: Places
    around: Places
    objective: Any
    zone: Any
    reach: Any
    ids: Any
    centers: Any
    floors: Any
    cover: Any
    retreat: Any
    sees: Any
    throws: Any
    spot_counts: Any
    covers: Any
    # Whether the map turns night lighting on (`mapgen.sim.mapkeys`).
    night: Any = False

    def padded(self, pad: Pad) -> StockTables:
        """The tables with their places, zone rectangles and reach padded by `pad` (`JaxBatch.padded`): no padded
        place is picked, padded rectangles are empty (min above max)."""
        return self._padded_by(pad, pad, pad)

    def places(self) -> int:
        """The longest list of places or rectangles of a stage."""
        lists = (self.spots, self.holds, self.guards, self.zone_areas, self.around)
        return max(self.zone.shape[1], *(np.shape(leaf)[1] for p in lists for leaf in p if np.ndim(leaf) > 1))

    def filled_up(self, places: int, areas: int) -> StockTables:
        """The tables with room for `places` places in each list and for a map of `areas` areas."""
        bits = -(-areas // 8)
        return self._padded_by(
            functools.partial(filled_up, places),
            functools.partial(filled_up, areas),
            functools.partial(filled_up, bits),
        )

    def _padded_by(self, pad_places: Pad, pad: Pad, pad_bits: Pad) -> StockTables:
        """The tables with the axes of the places, of the areas and of the bits of the areas padded by the three."""
        zone = np.asarray(self.zone)
        tables = StockTables(
            self.spots.padded(pad_places),
            self.holds.padded(pad_places),
            self.guards.padded(pad_places),
            self.zone_areas.padded(pad_places),
            self.around.padded(pad_places),
            self.objective,
            np.concatenate(
                [pad_places(zone[..., :2], np.inf, (1,)), pad_places(zone[..., 2:], -np.inf, (1,))], axis=-1
            ),
            pad(self.reach, np.iinfo(np.int32).max, (0,)),
            pad(self.ids, np.iinfo(np.int32).max, (0,)),
            pad(self.centers, 0.0, (0,)),
            pad(self.floors, 0.0, (0,)),
            pad(self.cover, -1, (0,)),
            pad(self.retreat, -1, (0,)),
            pad_bits(pad(self.sees, 0, (0,)), 0, (1,)),
            pad_bits(pad(self.throws, 0, (0,)), 0, (1,)),
            pad(self.spot_counts, 0, (0,)),
            pad(self.covers, 0, (0,)),
            self.night,
        )
        padded: StockTables = jax.tree_util.tree_map(jnp.asarray, tables)
        return padded


class StockState(NamedTuple):
    """What the stock defenders keep between calls: P each, P x A about each agent, or P x P about each teammate."""

    mode: Any  # one of `IDLE`, `GUARD`, `LOOK`, `RETAKE`, `COMBAT`, `HOLD`
    area: Any  # the area it goes to, -1 for none
    stage: Any  # the stage it is in
    leave_at: Any  # when it leaves its guard or hiding spot, inf before it arrives
    called: Any  # bool: its time to leave a guard for the contested point is drawn
    counter_since: Any  # when it first acted in this counterattack, NaN outside one
    known_at: Any  # P x A: the last news it had of an enemy, -inf for an enemy it does not know
    seen_for: Any  # P x A: the seconds it has seen an enemy in all, since it last forgot them
    where: Any  # P x A: the area it last knew the enemy in
    where_at: Any  # P x A x 3: the place in it
    seen_at: Any  # P x A: when it last saw each agent, -inf before
    last_seen: Any  # when it last saw any enemy
    look_after: Any  # when it follows a sound again
    health: Any  # its health at the last call
    was_alive: Any
    saw_mate: Any  # P x P: the teammates it saw at the last call
    positions: Any  # A x 3: where the agents were at the last call
    time: Any  # scalar: the time of the last call, NaN before the first
    primary: Any  # the enemy its eyes chose, -1 for none
    foe: Any  # the enemy its fight is about, -1 outside a fight
    foe_at: Any  # when it last asked whether to exchange that enemy
    foe_line: Any  # bool: whether the line to that enemy was open then
    foe_seen: Any  # when it last saw that enemy
    chased: Any  # the enemy it chases, -1 for none
    ask_at: Any  # when its fight, or its chase while that runs, asks next whether it sees its enemy
    turn_until: Any  # until when its fight keeps its head on an enemy it does not see
    attack_at: Any  # when its last attack began
    chase_at: Any  # from when on its fight goes after its enemy, -inf for at once
    view_since: Any  # P x A: since when it sees each enemy without a break, NaN for one it does not see
    # A: when each agent spawned, -inf for who was there from the start, and its respawns at the last call.
    spawned_at: Any
    spawns: Any
    drawn: Any  # len(STOCK_SETTINGS): where this round's settings lie between the ends of `StockParams`
    target: Any  # the enemy it aims at, -1 for none
    since: Any  # when it began to see that enemy without a break
    burst_end: Any  # until when it holds its trigger, -inf before it first pressed it
    still: Any  # when its head last turned fast
    off: Any  # units: how far off its aim is now ...
    drift: Any  # ... and how fast that changes, in units a second ...
    renew_at: Any  # ... until this time
    glide_rate: Any  # P x 3: how fast `look_at` nears its target, in units a second, until `renew_at`
    bearing: Any  # P x 2: the yaw and pitch in degrees it last looked along (without a motor: to its target)
    posture: Any  # an index into `STANCES`: how it fights this target in place
    rise_at: Any  # when it stands up for a tick again if it fights crouched
    aware: Any  # whether its head follows `target`: it has recognised it
    tracks_until: Any  # when the last look at `target` that was granted ends
    sighted: Any  # whether its head was once on the point it follows
    aims_until: Any  # until when it holds its sights up on a retreat
    look_at: Any  # P x 3: the point in the world its head is on or turns to, the aim error left out
    look_until: Any  # when that look ends, -inf for none
    look_first: Any  # bool: only a look of the same rank ends it early, which a sound of footsteps is not
    # A: since when each agent lives (inf while it is dead), for all of the team's bots alike.
    alive_since: Any
    # P: the enemy the bot began its last try with a rocket for, that enemy's area then, the point it aims at (P x 3),
    # when it began that try, whether it still holds the round of it, and until when it holds the fire of its gun.
    rocket_foe: Any
    rocket_area: Any
    rocket_at: Any
    rocket_since: Any
    rocket_up: Any
    rocket_busy: Any
    lost_who: Any  # the enemy it saw last, -1 for none
    known_since: Any  # P x A: when it last came to know of each agent, NaN for an agent it does not know of
    suppress_until: Any  # when it stops firing at a lost enemy's place, -inf when it does not
    suppress_from: Any  # P x 3: that place
    # P for each list of `NAMED`: the places the team is to throw at.
    named: Any  # the area, -1 for none
    named_at: Any  # the middle, a point (3)
    named_until: Any
    thrown: Any  # bool: a bot has thrown at it
    point_at: Any  # scalar: when the places in and around the point are named again
    death_area: Any  # the area it died in last, -1 before that ...
    death_load: Any  # ... the number of the deaths there right after ...
    death_at: Any  # ... and when that was
    think_at: Any  # when it looks for a place to throw at again
    tries: Any  # the places it found out of reach in the look for a throw under way, -1 without one
    throw_at: Any  # when its last throw began ...
    throw_until: Any  # ... and when that grenade leaves its hand
    cover: Any  # the area it goes to for a reload or because it is scared, -1 for none
    cover_until: Any  # when it reloads wherever it is, -inf outside a retreat
    attacks: Any  # whether it attacks: a fight that found it calm enough
    scared: Any  # whether it goes to cover because of its arousal
    runs_off: Any  # whether `cover` is no cover, but the way from its enemy that it takes without one
    fight: Any  # what it does in an attack, one of `NO_FIGHT` to `SEARCH`
    fight_at: Any  # the area of its firing position, -1 for none
    fight_until: Any  # when it leaves its place or its posture
    fight_low: Any  # since when it crouches at its firing position, inf while it stands there
    fight_from: Any  # P x 2: where a leg of its advance began
    fight_leg: Any  # the units of that leg
    post: Any  # the firing position it chose last, -1 for none
    post_until: Any  # until when it gets that one again without a test
    still_since: Any  # since when it hasn't moved or reloaded
    idle_since: Any  # since when it is idle for the game, which also ends with a shot, a new action or a guard's place
    walk_to: Any  # the area of the walk its legs are asked for, -1 for none
    walk_rank: Any  # the rank of that walk
    walk_leg: Any  # the units from `fight_from` after which it ends, inf for all the way
    turns_from: Any  # scalar: the time up to which the turns for a new path are spent, NaN before the first call
    danger_since: Any  # P x (`DANGERS` * A): when each grenade and charge on the ground came into view, inf without
    flee_to: Any  # the area it runs to from one of them, -1 for none
    flee_until: Any  # when it gives that up, -inf when it does not run
    # bool: it counts as in a fight. A fight that ends with the bot alive ends that, its death does not
    # (`CINSBotCombat::OnEnd`), so the arousal of the next life rises from the spawn on.
    in_combat: Any
    arousal: Any  # how excited it is, from 0
    aroused_at: Any  # when that changes next
    fired_at: Any  # when it last fired
    sprints: Any  # bool: it goes on sprinting until something ends that
    low: Any  # the low posture it keeps in the same way, an index into `STANCES`, 0 for none
    low_until: Any  # until when nothing but a reload or a run to cover replaces that posture
    silhouette_at: Any  # when it next asks what silhouette its enemy has
    silhouettes: Any  # P x A: the silhouette of each agent at the last scan (`mapgen.sim.silhouettes`)
    scan_at: Any  # when the next scan is
    places: Any  # P x `PLACES`: the areas it is to look at, the first one first, -1 past the last one
    place_ranks: Any  # how important each of them is
    place_until: Any  # when each of them is out of date
    stood_since: Any  # since when it has not moved, inf while it moves
    view_checked: Any  # when it last looked whether it faces a wall
    reloading: Any  # bool: a reload was under way at the last call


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


def reached_areas(sim_map: SimMap, stage: int) -> list[int]:
    """The areas within `REACH` (x-y) of a stage's objective that its defender spawn reaches, in area-id order."""
    st = sim_map.stages[stage]
    if st.objective is None or st.defender_spawn is None:
        return []
    graph = sim_map.graph("stock_bot")
    reached: set[int] = set()
    for source in (a for a in st.defender_spawn.nav_areas if a in graph):
        if source not in reached:
            reached |= set(nx.descendants(graph, source)) | {source}
    ox, oy = st.objective.position[0], st.objective.position[1]
    return sorted(
        area.id
        for area in sim_map.areas
        if area.id in reached and float(np.hypot(area.center[0] - ox, area.center[1] - oy)) <= REACH
    )


def _spots_of(area: SimArea) -> int:
    """How many hiding spots of `area` the bots use: the game leaves out the exposed ones."""
    flags = area.hiding_spot_flags or (0,) * len(area.hiding_spots)
    return sum(not flag & HidingSpotFlag.EXPOSED for flag in flags)


def _around(sim_map: SimMap, stage: int) -> set[int]:
    """The areas around the point of a stage (`CollectControlPointAreas`)."""
    by_id, zone = {a.id: a for a in sim_map.areas}, set(sim_map.stages[stage].objective_areas)
    walks = nx.DiGraph()
    for e in sim_map.edges:
        rise = by_id[e.target].center[2] - by_id[e.source].center[2]
        steps = e.kind == "walk" or (e.kind == "drop" and rise >= -SPOT_DROP)
        if e.stock_bots and not e.inferred and steps:
            walks.add_edge(e.source, e.target, distance=e.distance)
    starts = {b for a in zone if a in walks for b in walks.successors(a)} - zone
    if not starts:
        return set()
    return set(nx.multi_source_dijkstra_path_length(walks, starts, cutoff=SPOT_REACH, weight="distance")) - zone


def _held_spots(sim_map: SimMap, stage: int) -> dict[int, int]:
    """The areas around the point of a stage with the number of hiding spots a holder may take in each: no exposed ones,
    or only those when there are no others. An area that the defenders' spawn does not reach is out: the game's bot
    gives up the way there and takes the next spot."""
    st = sim_map.stages[stage]
    if st.defender_spawn is None:
        return {}
    by_id, near = {a.id: a for a in sim_map.areas}, _around(sim_map, stage)
    graph = sim_map.graph("stock_bot")
    spawns = [a for a in st.defender_spawn.nav_areas if a in graph]
    near &= set(spawns).union(*(nx.descendants(graph, a) for a in spawns))
    hidden = {a: n for a in sorted(near) if (n := _spots_of(by_id[a])) > 0}
    return hidden or {a: n for a in sorted(near) if (n := len(by_id[a].hiding_spots)) > 0}


def _guard_areas(sim_map: SimMap, zone: SimZone | None) -> dict[int, int]:
    """The areas of a zone's spawn points, with how many points each holds; every area of a zone without points."""
    if zone is None:
        return {}
    near = [a for a in sim_map.areas if a.id in set(zone.nav_areas)]
    if not near or not zone.spawn_points:
        return dict.fromkeys(sorted(zone.nav_areas), 1)
    centers = np.array([a.center for a in near])
    found = [near[int(((centers - np.asarray(p)) ** 2).sum(axis=1).argmin())].id for p in zone.spawn_points]
    return {a: found.count(a) for a in sorted(set(found))}


def _places(weights: Sequence[dict[int, int]], least: int = 0) -> Places:
    """The places of each stage. With `least` their number is rounded up to it and else to the next power of two, for a
    list whose length follows from distances: maps that differ in nothing else share a compiled step."""
    width = max([len(w) for w in weights] + [1])
    width = max(least, 1 << (width - 1).bit_length()) if least else width
    areas = np.full((max(len(weights), 1), width), -1, np.int32)
    running = np.full(areas.shape, np.inf, np.float32)
    total = np.zeros(len(areas), np.float32)
    for s, w in enumerate(weights):
        areas[s, : len(w)] = list(w)
        running[s, : len(w)] = np.cumsum(list(w.values()))
        total[s] = sum(w.values())
    return Places(areas, running, total)


def _cover_tables(sim_map: SimMap, reach: Sequence[int]) -> tuple[Any, Any, Any]:
    """`StockTables.cover`, `.retreat` and `.sees`: the hiding spots count where a bot can go (`reach`)."""
    order = np.argsort([a.id for a in sim_map.areas], kind="stable")
    count = len(order)
    areas = [sim_map.areas[i] for i in order]
    centers = np.array([a.center for a in areas], np.float32).reshape(count, 3)
    near = np.full((count, COVER_NEAR), -1, np.int32)
    spots = np.array([i for i, a in enumerate(areas) if a.hiding_spots and a.id in set(reach)], np.int64)
    if len(spots):
        ids = np.array([areas[i].id for i in spots], np.int32)
        for i, center in enumerate(centers):
            far = np.linalg.norm(centers[spots] - center, axis=1)
            best = np.argsort(far, kind="stable")[:COVER_NEAR]
            best = best[far[best] <= COVER_SEARCH]
            near[i, : len(best)] = ids[best]
    return near, _retreat_table(sim_map, reach), _by_id(sim_map, sim_map.visibility)


def _retreat_table(sim_map: SimMap, reach: Sequence[int]) -> Any:
    """`StockTables.retreat`: of the areas that a bot can walk to from each one within `RETREAT_LENGTH` of it."""
    centers = {a.id: np.asarray(a.center, np.float64) for a in sim_map.areas}
    graph, goals = sim_map.graph("stock_bot"), set(reach)
    turns = 2.0 * np.pi * np.arange(RETREAT_WAYS) / RETREAT_WAYS
    ways = np.stack([np.cos(turns), np.sin(turns)], axis=1)
    table = np.full((len(centers), RETREAT_WAYS), -1, np.int32)
    for row, start in enumerate(sorted(centers)):
        found, open_ = {start}, [start] if start in graph else []
        while open_:
            for area in graph.successors(open_.pop()):
                if area not in found and np.linalg.norm(centers[area] - centers[start]) <= RETREAT_LENGTH:
                    found.add(area)
                    open_.append(area)
        ends = sorted((found - {start}) & goals)
        if ends:
            out = np.array([centers[a][:2] - centers[start][:2] for a in ends]) @ ways.T
            table[row] = np.array(ends, np.int32)[out.argmax(axis=0)]
    return table


def _spot_covers(sim_map: SimMap) -> tuple[Any, Any]:
    """`StockTables.spot_counts` and `StockTables.covers`. On a map without walls every spot has cover all round."""
    areas = sorted(sim_map.areas, key=lambda a: a.id)
    counts = np.array([len(a.hiding_spots) for a in areas], np.int32)
    if sim_map.hull_field is None or not counts.any():
        return counts, np.where(counts > 0, 0xFF, 0).astype(np.uint8)
    spots = np.array([p for a in areas for p in a.hiding_spots], np.float32) + np.array(
        [0.0, 0.0, COVER_EYE], np.float32
    )
    ways = np.zeros((len(COVER_WAYS), 3), np.float32)
    ways[:, :2] = list(COVER_WAYS.values())
    steps = np.linspace(0.0, 1.0, 13, dtype=np.float32)[:, None]
    points = spots[:, None, None] + ways[:, None] * steps
    solid = np.asarray(sightfield.solid_at(sightfield.view_grid_of(sim_map.hull_field), jnp.asarray(points)))
    # The game's line stops at everything, so glass, fences and grates are cover too.
    stops, sight = solid, sim_map.hull_field.sight
    if sight is not None:
        for clear in (sight.glass, sight.grate):
            if clear is not None:
                grid = jnp.asarray(clear), jnp.asarray(sight.origin)
                stops = stops | np.asarray(sightfield.solid_at(grid, jnp.asarray(points)))
    # A line that begins in a wall counts as none.
    blocked = stops[..., 1:].any(axis=-1) & ~solid[..., 0]
    bits = (blocked * np.array(list(COVER_WAYS), np.int32)).sum(axis=1)
    covers = np.zeros(len(areas), np.int32)
    np.bitwise_or.at(covers, np.repeat(np.arange(len(areas)), counts), bits)
    return counts, covers.astype(np.uint8)


def cover_direction(line: Any) -> Any:
    """The direction of `COVER_WAYS` that counts for a point which lies `line` (..., 3) from a hiding spot: the nearest
    of the two compass points and the middle between them, but for one quarter the middle alone
    (`HidingSpot::GetDirectionToPoint`)."""
    x, y = line[..., 0], line[..., 1]
    away = jnp.linalg.norm(line, axis=-1)
    east, north = x > 0, y > 0
    to_x, to_y = jnp.where(east, away, -away), jnp.where(north, away, -away)
    by_x = (x - to_x) ** 2 + y**2
    by_y = x**2 + (y - to_y) ** 2
    middle = (x - to_x / 2) ** 2 + (y - to_y / 2) ** 2
    corner = jnp.where(north, jnp.where(east, 0x08, 0x20), jnp.where(east, 0x02, 0x80))
    way = jnp.where(middle > by_x, jnp.where(east, 0x04, 0x40), corner)
    way = jnp.where((middle > by_y) & (by_x > by_y), jnp.where(north, 0x10, 0x01), way)
    return jnp.where(north & ~east, 0x20, way)


def _by_id(sim_map: SimMap, packed: Any) -> Any:
    """A matrix of area pairs in packed bits, with its rows and columns in the order of the area ids."""
    order = np.argsort([a.id for a in sim_map.areas], kind="stable")
    count = len(order)
    rows = np.unpackbits(np.asarray(packed), axis=1, count=count) if count else np.zeros((0, 0), np.uint8)
    return np.packbits(rows[np.ix_(order, order)], axis=1)


def _floor_of(area: SimArea) -> list[float]:
    """The row of `area` in `StockTables.floors`."""
    corners = np.asarray(area.corners, np.float64)
    (x0, y0), (x1, y1) = corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)
    heights = [
        corners[np.linalg.norm(corners[:, :2] - corner, axis=1).argmin(), 2]
        for corner in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    return [float(v) for v in (x0, y0, x1, y1, *heights)]


def _somewhere_in(tables: StockTables, area: Any, draws: Any) -> Any:
    """A point (P x 3) on the floor of each `area` (P), by two uniform numbers each (2 x P)."""
    floor, (u, v) = tables.floors[_row(tables, area)], draws
    shares = jnp.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=1)
    x, y = (floor[:, i] + share * (floor[:, i + 2] - floor[:, i]) for i, share in ((0, u), (1, v)))
    return jnp.stack([x, y, (shares * floor[:, 4:]).sum(axis=1)], axis=1)


def toss(  # noqa: PLR0917 - the pieces of one call
    walls: tuple[Any, ...], eye: Any, middle: Any, radius: Any, bodies: Any, feet: Any, tops: Any
) -> tuple[Any, Any, Any]:
    """Whether a grenade from `eye` (3) reaches the place round `middle` (3) with `radius`, the point (3) where it
    comes down and the seconds it flies there. The `walls` (`StockFacts.walls`) stop it, and those players `bodies` (A)
    whose `feet` (A x 3) and `tops` (A, a height) are on its way."""
    turns = 2.0 * np.pi * np.arange(TOSS_WAYS) / TOSS_WAYS
    ways = jnp.asarray(np.stack([np.cos(turns), np.sin(turns), np.zeros(TOSS_WAYS)], axis=1), jnp.float32)
    over = middle + jnp.asarray([0.0, 0.0, TOSS_RISE])
    rim = over + ways[:, None] * (radius * jnp.arange(1, TOSS_RIM + 1) / TOSS_RIM)[None, :, None]
    free = jnp.cumprod(~sightfield.solid_at(walls, rim), axis=1)
    ends = jnp.asarray([TOSS_RIM // 2 - 1, TOSS_RIM - 1])
    points = jnp.concatenate([over[None], rim[:, ends].reshape(-1, 3)])
    usable = jnp.concatenate([jnp.ones(1, jnp.bool_), free[:, ends].reshape(-1) > 0])

    # The low and the high arc to each point (K x 2).
    line = points - eye
    away = jnp.maximum(jnp.linalg.norm(line[:, :2], axis=1), 1.0)
    ahead = line[:, :2] / away[:, None]
    square = TOSS_SPEED**2
    root = square**2 - TOSS_FALL * (TOSS_FALL * away**2 + 2.0 * line[:, 2] * square)
    slope = (square + jnp.asarray([-1.0, 1.0]) * jnp.sqrt(jnp.maximum(root, 0.0))[:, None]) / (TOSS_FALL * away)[
        :, None
    ]
    level = TOSS_SPEED / jnp.sqrt(1.0 + slope**2)
    seconds = away[:, None] / level

    def place(time: Any, arcs: slice = slice(None)) -> Any:
        """Where the grenade of each of `arcs` is at `time` (K x 2 x T)."""
        flat, steep = level[:, arcs, None], (slope * level)[:, arcs, None]
        ground = eye[:2] + ahead[:, None, None] * (flat * time)[..., None]
        height = eye[2] + steep * time - 0.5 * TOSS_FALL * time**2
        return jnp.concatenate([ground, height[..., None]], axis=-1)

    # It flies on past the point until it meets something, which must be near the point.
    past = TOSS_NEAR / TOSS_SPEED * TOSS_TAIL * jnp.arange(1, 13, dtype=jnp.float32) / 12.0
    walled = []
    for arc, count in enumerate(TOSS_SAMPLES):
        one = slice(arc, arc + 1)
        share = jnp.arange(1, count + 1, dtype=jnp.float32) / count
        times = jnp.concatenate([seconds[:, one, None] * share, seconds[:, one, None] + past], axis=-1)
        hits = sightfield.solid_at(walls, place(times, one))
        first = jnp.take_along_axis(times, hits.argmax(axis=-1)[..., None], axis=-1)[..., 0]
        walled.append(jnp.where(hits.any(axis=-1), first, jnp.inf))
    wall = jnp.concatenate(walled, axis=1)
    # The player it meets first (K x 2 x A).
    offset = feet[:, :2] - eye[:2]
    along, aside = offset @ ahead.T, offset[:, :1] * ahead[:, 1] - offset[:, 1:] * ahead[:, 0]
    passes = jnp.maximum(along.T - TOSS_BODY, 0.0)[:, None] / level[..., None]
    height = place(passes)[..., 2]
    meets = bodies & (along.T > 0.0)[:, None] & (jnp.abs(aside.T) < TOSS_BODY)[:, None]
    meets &= (height > feet[:, 2]) & (height < tops)
    body = jnp.where(meets, passes, jnp.inf).min(axis=-1)

    stop = jnp.minimum(wall, body)
    # It comes down one sample before what it meets.
    before = jnp.where(jnp.isfinite(stop), jnp.maximum(stop - seconds / jnp.asarray(TOSS_SAMPLES), 0.0), 0.0)
    down = place(before[..., None])[..., 0, :]
    reach = jnp.isfinite(stop) & (jnp.linalg.norm(down - points[:, None], axis=-1) < TOSS_NEAR)
    reach &= (usable & (root > 0.0))[:, None]
    best = reach.any(axis=1).argmax()
    way = jnp.where(reach[best, 0], 0, 1)
    return reach.any(), down[best, way], before[best, way]


def stock_tables(sim_map: SimMap, throw: Any = None) -> StockTables:
    """The tables of a map. `throw` is the throw matrix of its explosive tables; without one every throw lands."""
    by_id = {a.id: a for a in sim_map.areas}
    zones = [list(st.objective_areas) for st in sim_map.stages]
    # The game picks among the spots of the point's areas, and among the areas when they have none.
    spots = [{a: n for a in ids if (n := _spots_of(by_id[a])) > 0} or dict.fromkeys(ids, 1) for ids in zones]
    holds = [_held_spots(sim_map, s) for s in range(len(sim_map.stages))]
    guards = [_guard_areas(sim_map, st.defender_spawn) for st in sim_map.stages]
    stages = max(len(zones), 1)
    zone = np.zeros((stages, max([len(z) for z in zones] + [1]), 4), np.float32)
    zone[:, :, 0:2], zone[:, :, 2:4] = np.inf, -np.inf
    for s, ids in enumerate(zones):
        for z, area_id in enumerate(ids):
            corners = np.asarray(by_id[area_id].corners, np.float32)[:, :2]
            zone[s, z, 0:2], zone[s, z, 2:4] = corners.min(axis=0), corners.max(axis=0)
    objective = np.zeros((stages, 3), np.float32)
    for s, st in enumerate(sim_map.stages):
        if st.objective is not None:
            objective[s] = st.objective.position
    reach = sorted({a for s in range(len(sim_map.stages)) for a in reached_areas(sim_map, s)})
    tables = StockTables(
        _places(spots),
        _places(holds),
        _places(guards),
        _places([dict.fromkeys(ids, 1) for ids in zones]),
        _places([dict.fromkeys(sorted(_around(sim_map, s)), 1) for s in range(len(sim_map.stages))], AROUND_PLACES),
        objective,
        zone,
        np.array(reach or [-1], np.int32),
        np.array(sorted(by_id), np.int32),
        np.array([by_id[a].center for a in sorted(by_id)], np.float32),
        np.array([_floor_of(by_id[a]) for a in sorted(by_id)], np.float32),
        *_cover_tables(sim_map, reach),
        _by_id(sim_map, np.full_like(np.asarray(sim_map.visibility), 0xFF) if throw is None else throw),
        *_spot_covers(sim_map),
        night=np.bool_(mapkeys.night_lighting(sim_map)),
    )
    built: StockTables = jax.tree_util.tree_map(jnp.asarray, tables)
    return built


def named_areas(tables: StockTables) -> list[int]:
    """Every area the policy can send a bot to, which the walk tables must hold (`JaxPolicies`)."""
    parts = (tables.spots.areas, tables.holds.areas, tables.guards.areas, tables.zone_areas.areas, tables.reach)
    return sorted({int(a) for part in parts for a in np.asarray(part).ravel() if a >= 0})


@functools.cache
def _holder_class() -> int:
    """The number of the class `HOLDER` in the kits."""
    return live_classes.names(live_classes.load()).index(HOLDER)


def server_clock(key: Any) -> Any:
    """The time on the server's clock, seconds since it loaded the map, when the round with this key begins: any moment
    of `CLOCK_SPAN`. All bots of a round share it, as in the game, so in each round other bots draw a low number.
    0 without a key."""
    if key is None:
        return 0.0
    return jax.random.uniform(jax.random.fold_in(key, CLOCK_SEED), maxval=CLOCK_SPAN)


def idle_draw(agent: Any, now: Any, seconds: float = IDLE_SLOT) -> Any:
    """The number from 0 to 1 the game draws for a bot in each slot of `seconds`; under 0.5, which is a third of
    the slots, an idle bot guards a spawn point (`CINSNextBot::TransientlyConsistentRandomValue`). `now` is the time on
    the server's clock, which runs on from round to round."""
    slot = jnp.floor(now / seconds + _SLACK) + 1.0
    return jnp.abs(jnp.cos((agent + 1) * slot))


def _pick(places: Places, stage: Any, draw: Any) -> Any:
    """A place of the stage for each uniform number of `draw`, -1 when the stage has none."""
    at = (draw[:, None] * places.total[stage] >= places.running[stage][None, :]).sum(axis=1)
    picked = places.areas[stage][jnp.clip(at, 0, places.areas.shape[1] - 1)]
    return jnp.where(places.total[stage] > 0, picked, -1)


def _goes_to(tables: StockTables, stage: Any, area: Any) -> Any:
    """Whether the defenders of the stage can go to each `area` (any shape)."""
    at = jnp.clip(jnp.searchsorted(tables.reach, area, method="scan_unrolled"), 0, tables.reach.shape[0] - 1)
    return (tables.reach[at] == area) | (tables.zone_areas.areas[stage] == area[..., None]).any(axis=-1)


def _between(bounds: tuple[float, float], draw: Any) -> Any:
    return bounds[0] + (bounds[1] - bounds[0]) * draw


def _capturing(tables: StockTables, obs: TeamObservations, stage: Any, foes: Any) -> jax.Array:
    """Whether a living attacker stands inside the active objective's areas."""
    xy = obs.positions[:, :2]
    box = tables.zone[stage]
    inside = (
        (xy[:, None, 0] >= box[None, :, 0])
        & (xy[:, None, 1] >= box[None, :, 1])
        & (xy[:, None, 0] <= box[None, :, 2])
        & (xy[:, None, 1] <= box[None, :, 3])
    ).any(axis=1)
    capturing: jax.Array = (inside & foes).any() & (obs.objective_index >= 0) & obs.active
    return capturing


def _sounds(
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, foes: Any
) -> tuple[jax.Array, jax.Array]:
    """P x A each: the enemies whose shot, and those whose footsteps, each bot hears now."""
    now, before = obs.time, state.time
    away = jnp.sqrt(obs.squared_distance)
    reach = facts.gun_range * jnp.where(facts.gun_silenced, settings.silenced, 1.0)
    shots = (foes & (facts.shot_time > before))[None, :] & (away <= reach[None, :])
    step = jnp.floor(now / STEP_EVERY + _SLACK) != jnp.floor(before / STEP_EVERY + _SLACK)
    speed = jnp.linalg.norm(obs.positions - state.positions, axis=1) / jnp.maximum(now - before, _SLACK)
    told = told_steps(obs.squared_distance, speed, due=step, listens=obs.alive, foes=foes[None, :])
    return shots, told


def _alerted(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, foes: Any, draws: Any
) -> tuple[jax.Array, jax.Array]:
    """The places that catch the attention of each bot now, by an enemy's footsteps, weapon light and shot and by a
    teammate's death (P x 4, an area or -1 each), and the seconds until another sound or light can. Of these three
    only one counts at a time; which one comes first within a decision is not known, so the highest rank does."""
    now = obs.time
    away = jnp.sqrt(obs.squared_distance)
    loud_enough, walks = _sounds(obs, facts, state, settings, foes)
    combat = now - facts.shot_time[obs.players] < COMBAT_FOR - _SLACK
    # The best chance first; each case that fails leaves the draw to the next one.
    looks = (state.places[:, 0] >= 0)[:, None]
    chances = [
        jnp.where(facts.agent_ahead & facts.agent_open, SHOT_SEEN[0], 0.0),
        jnp.where(facts.agent_open & ~looks, SHOT_OPEN[0], 0.0),
        jnp.where(away <= SHOT_RANGE, SHOT_CHANCE, 0.0),
    ]
    short = 1.0 - (1.0 - chances[0]) * (1.0 - chances[1])
    drawn = short + (1.0 - short) * chances[2]
    heard = jnp.where(loud_enough & (drawn > 0.0) & ~combat[:, None], away, jnp.inf)
    who = jnp.arange(heard.shape[0]), heard.argmin(axis=1)
    # A draw that fails starts no wait, so each further shot of a burst draws again.
    goes = jnp.isfinite(heard.min(axis=1)) & (draws[:, 0] < drawn[who])
    shot_at = jnp.where(goes, facts.agent_area[who[1]], -1)
    shot_wait = jnp.where(draws[:, 0] < short[who], SHOT_SEEN[1], SHOT_WAIT)

    # A bot that is not in combat only turns to footsteps with a clear line (`_look`).
    walks = jnp.where(walks & (combat[:, None] | ~facts.agent_open), away, jnp.inf)
    step_at = jnp.where(jnp.isfinite(walks.min(axis=1)), facts.agent_area[walks.argmin(axis=1)], -1)

    fell = state.was_alive & ~obs.alive
    mates = away[:, obs.players]
    notices = fell[None, :] & (state.saw_mate | (mates <= settings.death_radius))
    where = facts.agent_area[obs.players][jnp.argmax(notices, axis=1)]
    death_at = jnp.where(notices.any(axis=1) & (draws[:, 1] < DEATH_CHANCE), where, -1)

    low, high = STEP_WAIT
    follows = now >= state.look_after - _SLACK
    lit = (facts.lit_user >= 0) & (facts.lit_time >= 0.0) & (facts.lit_time > state.time)
    light_at = jnp.where(lit, facts.agent_area[jnp.maximum(facts.lit_user, 0)], -1)
    step_at = jnp.where(follows, step_at, -1)
    light_at = jnp.where(follows & (step_at < 0), light_at, -1)
    shot_at = jnp.where(follows & (step_at < 0) & (light_at < 0), shot_at, -1)
    wait = jnp.where(shot_at >= 0, shot_wait, low + jnp.floor((high + 1 - low) * draws[:, 2]))
    sound = (step_at >= 0) | (light_at >= 0) | (shot_at >= 0)
    return jnp.stack([step_at, light_at, shot_at, death_at], axis=1), jnp.where(sound, wait, 0.0)


class _Places(NamedTuple):
    """The places each bot is to look at (the `StockState` fields of the same names)."""

    places: Any
    place_ranks: Any
    place_until: Any


def _listed(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables, obs: TeamObservations, kept: _Places, new: Any, ranks: Any, done: Any
) -> _Places:
    """The list of each bot after the places `new` (P x N, -1 for none) of the `ranks` (N) came up, and without its
    first one where it is through with that (`done`)."""
    now, held = obs.time, kept.places.shape[1]
    old = kept.places.at[:, 0].set(jnp.where(done, -1, kept.places[:, 0]))
    tidies = done | (new >= 0).any(axis=1)
    areas = jnp.concatenate([old, new], axis=1)
    rank = jnp.concatenate([kept.place_ranks, jnp.broadcast_to(ranks, new.shape)], axis=1).astype(jnp.int8)
    until = jnp.concatenate([kept.place_until, jnp.full(new.shape, now + PLACE_FOR, jnp.float32)], axis=1)
    at = tables.centers[_row(tables, areas)]
    away = jnp.linalg.norm(at - obs.positions[obs.players][:, None], axis=-1)
    near = jnp.linalg.norm(at[:, held:, None] - at[:, None], axis=-1) < PLACE_APART
    near |= areas[:, held:, None] == areas[:, None]
    earlier = jnp.arange(areas.shape[1])[None, :] < jnp.arange(held, areas.shape[1])[:, None]
    twice = (near & earlier[None] & (areas >= 0)[:, None]).any(axis=2)
    stays = (areas >= 0) & (now <= until + _SLACK) & (away >= PLACE_DONE)
    stays = stays.at[:, held:].set(stays[:, held:] & ~twice)
    order = jnp.lexsort((away, -rank, ~stays), axis=1)[:, :held]

    def taken(values: Any, before: Any) -> Any:
        return jnp.where(tidies[:, None], jnp.take_along_axis(values, order, axis=1), before)

    return _Places(
        taken(jnp.where(stays, areas, -1), kept.places), taken(rank, kept.place_ranks), taken(until, kept.place_until)
    )


def no_facts(obs: TeamObservations) -> StockFacts:
    """The facts of a world that publishes no engine events: nobody fires, and a bot sees no teammate."""
    agents, players = obs.positions.shape[0], obs.players.shape[0]
    areas = jnp.full(agents, -1, jnp.int32).at[obs.players].set(obs.nav_area)
    return StockFacts(
        agent_alive=jnp.ones(agents, jnp.bool_),
        agent_eyes=obs.positions + jnp.asarray([0.0, 0.0, STAND_EYE_HEIGHT], jnp.float32),
        agent_area=areas,
        health=jnp.zeros(players, jnp.float32),
        shot_time=jnp.full(agents, -jnp.inf, jnp.float32),
        shot_target=jnp.full(agents, -1, jnp.int32),
        gun_range=jnp.zeros(agents, jnp.float32),
        gun_silenced=jnp.zeros(agents, jnp.bool_),
        agent_ahead=jnp.zeros((players, agents), jnp.bool_),
        agent_open=jnp.zeros((players, agents), jnp.bool_),
        sees_teammate=jnp.zeros((players, players), jnp.bool_),
        agent_light=jnp.ones(agents, jnp.float32),
        agent_stance=jnp.zeros(agents, jnp.int32),
        agent_body=jnp.full(agents, jnp.nan, jnp.float32),
        lit_time=jnp.full(players, -1.0, jnp.float32),
        lit_user=jnp.full(players, -1, jnp.int32),
        kit_class=jnp.full(players, -1, jnp.int32),
        gun_suppresses=jnp.full(agents, jnp.nan, jnp.float32),
        danger_seen=jnp.zeros((players, DANGERS * agents), jnp.bool_),
        danger_away=jnp.full((players, DANGERS * agents), jnp.inf, jnp.float32),
    )


def aim_offset(settings: StockSettings, distance: Any, light: Any, seen_for: Any, steady_for: Any) -> Any:
    """How many units a stock bot's aim is off at a target `distance` away in a nav area with `light` (0 to 1), after it
    saw that target for `seen_for` seconds in all and held its head still for `steady_for`."""
    share = distance / AIM_FAR
    dark = 1.0 - jnp.clip(light, 0.0, 1.0)
    amount = (settings.aim_near + (settings.aim_far - settings.aim_near) * share) * (
        1.0 + (settings.dark_amount - 1.0) * dark
    )
    settle = (settings.settle_near + (settings.settle_far - settings.settle_near) * share) * (
        1.0 + (settings.dark_time - 1.0) * dark
    )
    return jnp.maximum(
        amount * jnp.clip(1.0 - seen_for / settle, 0.0, 1.0), HEAD_ERROR * jnp.clip(1.0 - steady_for, 0.0, 1.0)
    )


def arousal_factor(level: Any, calm: Any, middle: Any, high: Any) -> Any:
    """What a bot at arousal `level` multiplies a setting with. The game takes the whole part of the level."""
    part = jnp.floor(level) / AROUSAL_MIDDLE
    return jnp.where(
        part <= 1.0, calm + (middle - calm) * part, middle + (high - middle) * jnp.clip(part - 1.0, 0.0, 1.0)
    )


def excite(settings: StockSettings, level: Any, *, suppressed: Any, fired_ago: Any, fights: Any) -> Any:
    """The arousal of each bot after a step from `level`. `fired_ago` is the time since its last shot in seconds."""
    causes = [suppressed, fired_ago < FIRED_LATELY, fights | (fired_ago <= IN_COMBAT)]
    highest = jnp.select(causes, [settings.arousal_suppressed, settings.arousal_fire, settings.arousal_combat])
    own = -settings.falloff_suppressed
    step = jnp.select(causes, [own, own, -settings.falloff_combat])
    rises = causes[0] | causes[1] | causes[2]
    return jnp.where(
        rises,
        level + jnp.where(jnp.floor(level) < highest, step, 0.0),
        jnp.maximum(level - settings.falloff_default, 0.0),
    )


def _aroused(
    obs: TeamObservations, state: StockState, settings: StockSettings, live: Any
) -> tuple[StockSettings, Any, Any]:
    """The settings with the head's tracking and the recognition of each bot, its arousal and when that changes next."""
    now = obs.time
    due = live & (now >= state.aroused_at - _SLACK)
    level = excite(
        settings,
        state.arousal,
        suppressed=jnp.zeros_like(live) if obs.suppression is None else obs.suppression > SUPPRESSED,
        fired_ago=now - state.fired_at,
        fights=state.in_combat,
    )
    level = jnp.where(live, jnp.where(due, level, state.arousal), 0.0)
    s = settings
    own = settings._replace(
        tracking=s.tracking * arousal_factor(level, s.tracking_calm, s.tracking_middle, s.tracking_high),
        recognise=s.recognise * arousal_factor(level, s.recognise_calm, s.recognise_middle, s.recognise_high),
    )
    return own, level, jnp.where(due, now + AROUSAL_EVERY, state.aroused_at)


def first_shot_delay(settings: StockSettings, distance: Any, ranges: Any = RIFLE_RANGES) -> Any:
    """The attack delay: the seconds a target must be in sight before the bot may fire at it. `ranges` (... x 3) are
    those of its gun (`mapgen.sim.fireperception.BOT_ATTACK_RANGES`)."""
    hip, desired, longest = jnp.moveaxis(jnp.asarray(ranges, jnp.float32), -1, 0)
    # The game compares in this order: the hip range of a shotgun, larger than its desired one, only counts within that.
    factor = jnp.select(
        [distance > longest, distance > desired, distance > hip],
        [settings.delay_out, settings.delay_max, settings.delay_desired],
        settings.delay_hip,
    )
    return settings.attack_delay * factor


def steady_seconds(distance: Any) -> Any:
    """The seconds the bot's head must be still to fire at a target `distance` away."""
    (near, short), (far, long) = STEADY
    share = jnp.clip((distance - near) / (far - near), 0.0, 1.0)
    return jnp.where(distance < POINT_BLANK, 0.0, short + (long - short) * share)


def _group_middles() -> tuple[float, ...]:
    """The height of the middle of `GUT` in each stance; the chest's where a stance shows no stomach, as in the hit
    test (`mapgen.sim.jaxbullets.JaxBullets`)."""
    hits = bullet_hits.committed_map()
    return tuple(
        hits.middle(name, "stomach" if (hits.cells[i] == GUT).any() else "chest")
        for i, name in enumerate(bullet_hits.STANCES)
    )


def aim_error(distance: Any, stance: Any, off: Any, turn: Any = 0.0, eye: Any = STAND_EYE_HEIGHT) -> Any:
    """The degrees (yaw and pitch) between `bullet_hits.CENTRE_LINE` of the target and where a bot points, at a
    target `distance` away in `stance` with an aim that is `off` units off. `turn` (radians) is how far the target's
    body is turned to its left from facing the shooter. `eye` is how high the shooter's eye is above the target's
    feet: the bot looks from there to a bone that lies behind or in front of the target's centre line, where the hit
    test meets the bullet."""
    left, behind, up = jnp.moveaxis(jnp.asarray(BONE, jnp.float32)[stance], -1, 0)
    rise = HULL_UP * (up - jnp.asarray(HULL_MIDDLE, jnp.float32)[stance])
    side = left * jnp.cos(turn) - behind * jnp.sin(turn)
    deep = behind * jnp.cos(turn) + left * jnp.sin(turn)
    # The error lies across the line of fire, all of it: in the game it was up to 51 units there.
    more = off / jnp.sqrt(side**2 + rise**2)
    # The left of a target that faces the shooter is on the shooter's right, where the yaw is negative.
    middle = jnp.asarray(_group_middles(), jnp.float32)[stance]
    # The line from the eye to a point `deep` behind the centre line passes that line between the two heights.
    x, y = -side * (1.0 + more), up + rise * more - middle + (eye - middle) * deep / jnp.maximum(distance, 1.0)
    away = jnp.maximum(distance + deep, 1.0)
    return jnp.degrees(jnp.arctan(jnp.stack([x, y], axis=-1) / away[..., None]))


def aim_tolerance(distance: Any, seen_for: Any, steady_for: Any, newthreat: Any = BLOAT_SEEN) -> Any:
    """How many degrees the view of a bot that fires may be off the point it wants to aim at, `distance` away, after it
    saw that target for `seen_for` seconds in all and held its head still for `steady_for`. A target seen for at most
    `newthreat` seconds in all is a new one."""
    by_sight, by_head = BLOAT_FADE
    fresh = jnp.maximum(1.0 - seen_for / by_sight, 1.0 - steady_for / by_head)
    fresh = jnp.where(seen_for <= newthreat, jnp.clip(fresh, 0.0, 1.0), 0.0)
    bloat = 1.0 + (BLOAT - 1.0) * fresh * jnp.minimum(distance / BLOAT_RANGE, 1.0)
    return jnp.degrees(jnp.arctan(TOLERANCE * TARGET_WIDTH * bloat / jnp.maximum(distance, 1.0)))


def drawn_posture(distance: Any, draw: Any) -> Any:
    """The posture (an index into `STANCES`) in which a bot attacks a target `distance` away, by an even `draw`."""
    (near, first), (far, last) = POSTURES
    share = jnp.clip((distance - near) / (far - near), 0.0, 1.0)[..., None]
    steps = jnp.cumsum(jnp.asarray(first) + share * (jnp.asarray(last) - jnp.asarray(first)), axis=-1)[..., :-1]
    return (draw[..., None] >= steps).sum(axis=-1).astype(jnp.int32)


def attack_stance(posture: Any, area: Any, here: Any) -> Any:
    """The stance (an index into `STANCES`) of each bot that sees its enemy. In place it holds its `posture`.
    A bot whose orders take it to another `area` (-1: none) than the one it is in, as to cover, stands and fires on
    the way: 343 of 377 such rounds of the game's bots left standing."""
    return jnp.where((area < 0) | (area == here), posture, 0)


def _eye_over(facts: StockFacts, obs: TeamObservations, line: Any) -> Any:
    """How high the eye of each bot is above the feet of its target, `line` (P x 3) leading from its feet to theirs."""
    return jnp.asarray(EYES, jnp.float32)[facts.agent_stance[obs.players]] - line[:, 2]


class _Aim(NamedTuple):
    """The fields of `StockState` that the bot's gun keeps."""

    target: Any
    since: Any
    burst_end: Any
    still: Any
    off: Any
    drift: Any
    renew_at: Any
    glide_rate: Any
    bearing: Any
    posture: Any
    rise_at: Any
    aware: Any
    tracks_until: Any
    sighted: Any
    aims_until: Any


def bearings(line: Any) -> Any:
    """The yaw and pitch in degrees of each vector of `line` (P x 3)."""
    flat = jnp.hypot(line[:, 0], line[:, 1])
    return jnp.degrees(jnp.stack([jnp.arctan2(line[:, 1], line[:, 0]), jnp.arctan2(line[:, 2], flat)], axis=1))


def _directions(bearing: Any) -> Any:
    """The unit vector along each yaw and pitch in degrees (P x 2)."""
    yaw, pitch = jnp.radians(bearing[:, 0]), jnp.radians(bearing[:, 1])
    return jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=1)


def _apart(one: Any, other: Any) -> Any:
    """The yaw and pitch in degrees from bearing `other` to `one`, the short way round."""
    return (one - other + 180.0) % 360.0 - 180.0


class _Head(NamedTuple):
    """The fields of `StockState` that say how the head follows its target."""

    off: Any
    drift: Any
    renew_at: Any
    glide_rate: Any


def _follow(  # noqa: PLR0917 - the pieces of one call
    state: StockState,
    settings: StockSettings,
    now: Any,
    passed: Any,
    aware: Any,
    off: Any,
    gap: Any,
    wanted: Any,
    draw: Any,
    times: Any,
) -> tuple[_Head, Any, tuple[Any, Any]]:
    """How the head follows the target of each bot that is `aware` of one, where the point it is on lies from that
    target (P x 3, without the aim error) at the end of this step, up to which the motor turns the view, and how far off
    the aim is and where that point lies at `times` in it (P x T: P x T and P x T x 3).

    `passed` is the time in this step in which the head follows its target at all: none for a bot whose look has ended.
    `gap` is where that point lies now, and `off` how far off the aim is. Both keep their speed up to `renew_at`, within
    a step too, and then get the one that ends them in one tracking time."""
    ends = now + passed
    renews = aware & (state.renew_at < ends - _SLACK) & (passed > 0.0)
    before = jnp.where(renews, jnp.clip(state.renew_at - now, 0.0, passed), passed)
    old_off, old_gap = off, gap
    off, gap = off + state.drift * before, gap + state.glide_rate * before[:, None]
    drift = jnp.where(renews, (wanted - off) / settings.tracking, state.drift)
    rate = jnp.where(renews[:, None], -gap / settings.tracking[..., None], state.glide_rate)
    renew_at = jnp.where(renews, now + before + settings.tracking * _between(HEAD_RENEWS, draw), state.renew_at)
    after = passed - before
    times = jnp.minimum(times, passed[:, None])
    first, then = jnp.minimum(times, before[:, None]), jnp.maximum(times - before[:, None], 0.0)
    on_way = (
        old_off[:, None] + state.drift[:, None] * first + drift[:, None] * then,
        old_gap[:, None] + state.glide_rate[:, None] * first[..., None] + rate[:, None] * then[..., None],
    )
    return _Head(off + drift * after, drift, renew_at, rate), gap + rate * after[:, None], on_way


def _cosine(apart: Any) -> Any:
    """The cosine of the angle between two directions near the horizon that are `apart` (P x 2, yaw and pitch)."""
    return jnp.cos(jnp.radians(apart[:, 0])) * jnp.cos(jnp.radians(apart[:, 1]))


def _look_again(  # noqa: PLR0917 - the pieces of one call
    state: StockState, now: Any, still: Any, begins: Any, on_point: Any, scared: Any = False
) -> tuple[Any, Any, Any]:
    """When the look of each bot at its target ends, whether its head was once on the point it follows, and whether it
    asked for a look in this step. `begins`: the first look at a target, which is never refused; `still`: when the head
    last turned fast; `scared`: whether the bot retreats, with the look of a retreat."""
    lasts = jnp.where(scared, SCARED_LOOK_LASTS, LOOK_LASTS)
    # The last look granted began at `start`. The bot has asked again every `LOOK_ASKED` seconds since.
    start = state.tracks_until - lasts
    asked = jnp.floor((now - start + _SLACK) / LOOK_ASKED)
    asks_at = start + LOOK_ASKED * asked
    asks = (asked >= 1.0) & (asks_at > state.time + _SLACK)
    granted = asks & (asks_at - still >= LOOK_SETTLES - _SLACK)
    until = jnp.where(begins, now + lasts, jnp.where(granted, asks_at + lasts, state.tracks_until))
    return until, on_point | (state.sighted & ~begins), asks | begins


def _turn_head(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    who: Any,
    begins: Any,
    aware: Any,
    still: Any,
    wanted: Any,
    goal: Any,
    turn: Any,
    look: Any,
    passed: Any,
    draw: Any,
    scared: Any,
) -> tuple[_Head, tuple[Any, Any], Any, tuple[Any, Any], Any]:
    """How the head of each bot follows its target `who`, how many degrees its order leads off that target (P x 2) and
    how far that is from it in each server tick of the step (`TeamOrders.aim_path`), where the point it is on lies from
    the target (P x 3, without the aim error), and what `_look_again` says.
    `begins`: a first look at the target; `goal`: the aim error of the point the bot wants to aim at."""
    now, line = obs.time, obs.positions[who] - obs.positions[obs.players]
    distance, stance = jnp.linalg.norm(line, axis=1), facts.agent_stance[who]
    eye = _eye_over(facts, obs, line)
    straight, driven = bearings(line), ~jnp.isnan(look[:, 0])
    # The point the head is on moves on with its target. A new target finds it where it was, and there it has the aim
    # error in it already. A bot without a motor has no view that lags.
    old = state.look_at - obs.positions[obs.players]
    first = _directions(bearings(old) - goal) * jnp.linalg.norm(old, axis=1)[:, None] - line
    # The point of a head that stands still does not move on with its target.
    stood = state.sighted & (state.tracks_until <= state.time + _SLACK)
    was_at = jnp.where(stood[:, None], obs.positions[who], state.positions[who])
    gap = jnp.where(begins[:, None], first, state.look_at - was_at)
    gap = jnp.where((aware & driven)[:, None], gap, 0.0)
    state = state._replace(drift=jnp.where(begins, 0.0, state.drift))
    off = jnp.where(begins, wanted, state.off)
    kick = 0.0 if facts.aim_punch is None else facts.aim_punch
    beside = (
        _apart(look, straight) - aim_error(distance, stance, off, turn, eye) - _apart(bearings(line + gap), straight)
    )
    on_point = _cosine(beside.at[:, 1].add(kick)) > LOOK_ON
    tracks_until, sighted, asks = _look_again(state, now, still, begins, on_point, scared)
    # A bot without a motor has no head that stops.
    follows = jnp.where(driven & sighted, jnp.clip(tracks_until - now, 0.0, passed), passed)
    # The point may pass the bot on its way, so the head needs to know where it is in each server tick.
    passed = jnp.broadcast_to(passed, distance.shape)
    times = passed[:, None] * jnp.arange(1, HEAD_TICKS + 1) / HEAD_TICKS
    head, ahead, on_way = _follow(state, settings, now, follows, aware, off, gap, wanted, draw, times)
    ahead = jnp.where((aware & driven)[:, None], ahead, 0.0)
    error = aim_error(distance, stance, head.off, turn, eye) + _apart(bearings(line + ahead), straight)
    stopped = driven & sighted & (follows <= _SLACK) & (passed > 0.0)
    # Nor does a bot whose look has ended turn back what the kicks of its gun turned.
    climb = 0.0 if facts.view_climb is None else facts.view_climb
    error = jnp.where(stopped[:, None], _apart(look, straight).at[:, 1].add(climb), error)
    ways = jax.vmap(
        lambda o, g: aim_error(distance, stance, o, turn, eye) + _apart(bearings(line + g), straight),
        in_axes=1,
        out_axes=1,
    )(*on_way)
    path = (ways - error[:, None] + 180.0) % 360.0 - 180.0
    path = jnp.where((aware & driven & ~stopped & (passed <= TICK + _SLACK))[:, None, None], path, 0.0)
    return head, (error, path), ahead, (tracks_until, sighted), asks


def _keeps_fire(settings: StockSettings, suppression: Any, draw: Any) -> Any:
    """Whether each decision to fire stands under `suppression` (0 to 100), by a `draw` from 0 to 1."""
    share = suppression / 100.0
    low = jnp.where(share <= DROP_LOW[1], DROP_LOW[0] - share, DROP_LOW[2])
    high = jnp.where(share <= DROP_HIGH[1], DROP_HIGH[0] - share, DROP_HIGH[2])
    level = jnp.clip(settings.difficulty, 0.0, len(DROP_FACTORS) - 1.0)
    factor = jnp.interp(level, jnp.arange(len(DROP_FACTORS), dtype=jnp.float32), jnp.asarray(DROP_FACTORS))
    chance = factor * (low + (high - low) * level / (len(DROP_FACTORS) - 1.0))
    return (suppression <= DROPS_FIRE_FROM) | (draw <= chance)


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


class _Rocket(NamedTuple):
    """The fields of `StockState` that a bot's launcher keeps."""

    alive_since: Any
    rocket_foe: Any
    rocket_area: Any
    rocket_at: Any
    rocket_since: Any
    rocket_up: Any
    rocket_busy: Any


@functools.cache
def _rocket_times() -> tuple[float, float]:
    """The seconds from the start of a try until the RPG-7 can fire, and from its shot until the bot has its gun again:
    the engine's waits, and the measured switches of the launcher where they last longer. A stock bot is on the bot
    team, which takes a weapon out `BOT_DRAW_RATE` times as fast and puts it away no faster."""
    values = launcher_values("weapon_rpg7")
    away = values.get("switch_out_time_after_fire", values["switch_out_time"]) + DRAW_SECONDS / BOT_DRAW_RATE
    return max(ROCKET_AIM, values["switch_time"] / BOT_DRAW_RATE), max(ROCKET_AFTER, away)


def _aims_at_it(obs: TeamObservations, facts: StockFacts, who: Any) -> Any:
    """Whether the agent `who` (P) aims toward each bot (`CINSPlayer::IsThreatAimingTowardMe`), by the way its body
    faces. One without a body of its own faces who aims at it."""
    line = (obs.positions[obs.players] - obs.positions[who])[:, :2]
    body = facts.agent_body[who]
    along = line[:, 0] * jnp.cos(body) + line[:, 1] * jnp.sin(body)
    return jnp.isnan(body) | (along > AIMS_AT * jnp.linalg.norm(line, axis=1))


def _fire_rocket(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    threat: Any,
    looks: Any,
) -> tuple[Any, Any, Any, _Rocket]:
    """Whether each bot (P) fires a rocket now, at `rocket_area`, whether it begins a try, whether it is busy with its
    launcher, and what it keeps. `looks`: it looks for a target round its enemy `threat` now. The hook of the explosives
    fires the round and takes it off the kit."""
    now, count = obs.time, obs.alive.shape[0]
    since = jnp.where(facts.agent_alive, jnp.minimum(state.alive_since, now), jnp.inf)
    live = obs.alive & obs.active
    if obs.explosives is None:
        no = jnp.zeros(count, jnp.bool_)
        idle = _Rocket(
            since, state.rocket_foe, state.rocket_area, state.rocket_at, state.rocket_since, no, state.rocket_busy
        )
        return no, no, no, idle
    up_after, away = _rocket_times()
    held = obs.explosives[:, LAUNCHER] > 0
    began = jnp.where(live, state.rocket_since, -jnp.inf)
    busy_until = jnp.where(live, state.rocket_busy, -jnp.inf)
    # A try under way: the shot, or its end. The bot asks for the line to the place and not to the enemy; while the
    # enemy is still there, that is the line to them.
    foe = jnp.maximum(state.rocket_foe, 0)
    seen = jnp.where(
        facts.agent_area[foe] == state.rocket_area,
        facts.agent_open[jnp.arange(count), foe],
        _bit(tables.sees, _row(tables, obs.nav_area), _row(tables, state.rocket_area)),
    )
    up = state.rocket_up & live & held & (now - began <= ROCKET_LIMIT + _SLACK)
    up &= seen | (now - began <= ROCKET_AIM + _SLACK)
    shoots = up & seen & (now - began >= up_after - _SLACK)
    given_up = state.rocket_up & live & held & ~up
    # A new try.
    at = obs.positions[threat]
    near = jnp.linalg.norm(obs.positions[None] - at[:, None], axis=-1) <= settings.rocket_radius
    settled = foes & (now - since > ROCKET_GRACE)
    settled &= True if facts.agent_home is None else ~facts.agent_home
    group = near & settled[None]
    crowd = group.sum(axis=1) >= settings.rocket_cluster
    # The middle of the box round the group.
    low = jnp.where(group[..., None], obs.positions[None], jnp.inf).min(axis=1)
    high = jnp.where(group[..., None], obs.positions[None], -jnp.inf).max(axis=1)
    middle = (low + high) / 2.0 + jnp.asarray([0.0, 0.0, HULL_MIDDLE[0]], jnp.float32)
    away_from = jnp.linalg.norm(at - obs.positions[obs.players], axis=-1)
    far = away_from > jnp.maximum(ROCKET_NEAREST, settings.rocket_from)
    begins = looks & live & held & crowd & far & ~state.rocket_up & (now >= busy_until - _SLACK)
    busy_until = jnp.where(shoots | given_up, now + away, busy_until)
    kept = _Rocket(
        since,
        jnp.where(begins, threat, state.rocket_foe).astype(jnp.int32),
        jnp.where(begins, facts.agent_area[threat], state.rocket_area).astype(jnp.int32),
        jnp.where(begins[:, None], middle, state.rocket_at),
        jnp.where(begins, now, began),
        begins | (up & ~shoots),
        busy_until,
    )
    return shoots, begins, live & (kept.rocket_up | (now < busy_until)), kept


def stock_defenders(tables: StockTables) -> PolicyFn:
    """The stock-defender policy on a map's tables."""
    return functools.partial(_stock_defend, tables)


class _Knowledge(NamedTuple):
    """What each bot knows of the enemies after this call's news (the `StockState` fields of the same names)."""

    known_at: Any
    seen_for: Any
    where: Any
    where_at: Any
    seen_at: Any
    last_seen: Any


def _struck(obs: TeamObservations, facts: StockFacts, state: StockState, foes: Any, live: Any) -> jax.Array:
    """P x A: the enemies that hit each bot since the last call."""
    hurt = live & state.was_alive & (facts.health < state.health - _SLACK)
    by = (facts.shot_target[None, :] == obs.players[:, None]) & (facts.shot_time > state.time)[None, :]
    return hurt[:, None] & by & foes[None, :]


class _Look(NamedTuple):
    """Where each bot's head turns (the `StockState` fields of the same names)."""

    look_at: Any
    look_until: Any
    look_first: Any
    stood_since: Any
    view_checked: Any
    reloading: Any


def _view_wall(
    obs: TeamObservations, facts: StockFacts, state: StockState, live: Any, held: Any
) -> tuple[Any, Any, Any, Any, Any]:
    """Which bots turn away from a wall in front of them (`CINSBotBody::CheckBadViewTarget`) and to what point (P x 3),
    then the three `StockState` fields that say when each asks. `held`: a look that the bot keeps."""
    now, here = obs.time, obs.positions[obs.players]
    moved = jnp.linalg.norm((here - state.positions[obs.players])[:, :2], axis=1)
    stands = live & state.was_alive & (moved < VIEW_STILL * jnp.nan_to_num(now - state.time) - _SLACK)
    stood_since = jnp.where(stands, jnp.minimum(state.stood_since, state.time), jnp.inf)
    reloading = jnp.zeros_like(live) if obs.reloading is None else obs.reloading & live
    checks = live & (now - stood_since > VIEW_STOOD) & (now - state.view_checked > VIEW_AGAIN)
    checks |= reloading & ~state.reloading
    view_checked = jnp.where(checks, now, state.view_checked)
    yaw = jnp.radians(VIEW_YAW)
    # The motor adds a standing eye's height to a place it looks at, so the rise above the eye counts from the feet.
    out = jnp.asarray([VIEW_FAR * jnp.cos(yaw), VIEW_FAR * jnp.sin(yaw), VIEW_UP], jnp.float32)
    walled = jnp.zeros_like(live)
    if facts.view is not None:
        steep = jnp.abs(VIEW_PITCH * jnp.sin(jnp.radians(facts.view[:, 1]))) > VIEW_AHEAD
        walled = steep if facts.view_walled is None else steep | facts.view_walled
        # The look ranks as a fight's: it does not end the attack's aim (`KEEPS_AIM`) or the rocket's, and it ends
        # another look of its rank only once the head has been still (`LOOK_SETTLES`).
        busy = state.look_first & (now < state.look_until - _SLACK) & (now - state.still < LOOK_SETTLES - _SLACK)
        walled &= checks & ~held & ~busy & (now >= state.rocket_busy)
    return walled, here + out, stood_since, view_checked, reloading


def _look(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    live: Any,
    know: _Knowledge,
) -> _Look:
    """Where each bot turns its head while it sees no enemy. While it sees one, `_shoot` moves the point."""
    now, rows = obs.time, jnp.arange(obs.alive.shape[0])
    away, here = jnp.sqrt(obs.squared_distance), obs.positions[obs.players]
    seen = obs.enemies & live[:, None] & foes[None, :]
    sees = seen.any(axis=1)

    def nearest(which: Any) -> tuple[Any, Any]:
        return which.any(axis=1), jnp.where(which, away, jnp.inf).argmin(axis=1)

    at, until = state.look_at, jnp.where(live, state.look_until, -jnp.inf)
    first = state.look_first & (now < until - _SLACK)
    shots, steps = _sounds(obs, facts, state, settings, foes)
    fights = ~jnp.isneginf(know.known_at).all(axis=1)
    combat = now - facts.shot_time[obs.players] < COMBAT_FOR - _SLACK

    # Footsteps with a clear line turn a bot that knows no enemy and looks at nothing more important.
    walks, who = nearest(steps & facts.agent_open)
    walks &= live & ~fights & ~combat & ~first
    at = jnp.where(walks[:, None], obs.positions[who], at)
    until = jnp.where(walks, now + LOOK_STEPS, until)

    # The enemy it lost: their true place, while its attack still lasts.
    threat = know.known_at.argmax(axis=1)
    keeps = live & fights & ~sees & facts.agent_open[rows, threat] & (now - know.last_seen < KEEPS_AIM - _SLACK)
    at = jnp.where(keeps[:, None], obs.positions[threat], at)
    until = jnp.where(keeps, now + KEEPS_AIM, until)

    fired, shooter = nearest(shots & facts.agent_open)
    fired &= live & ~sees & ~combat
    at = jnp.where(fired[:, None], obs.positions[shooter], at)
    until = jnp.where(fired, now + LOOK_SHOT, until)
    # A bot that knew an enemy or fought turns only to who hit it from near or with a clear line.
    calm = jnp.isneginf(state.known_at).all(axis=1) & ~combat
    struck, attacker = nearest(
        _struck(obs, facts, state, foes, live) & ((away <= HIT_RANGE) | facts.agent_open | calm[:, None])
    )
    at = jnp.where(struck[:, None], obs.positions[attacker], at)
    until = jnp.where(struck, now + LOOK_HIT, until)

    # Its path turns the head of a bot that walks and looks at nothing else.
    if facts.view is not None:
        went = jnp.linalg.norm((here - state.positions[obs.players])[:, :2], axis=1) > 1.0
        ahead = here + settings.look_ahead * _directions(facts.view)
        # A bot that came to a new place by a respawn did not walk there.
        went &= live & state.was_alive & ~jnp.isnan(state.time)
        at = jnp.where((went & (now >= until - _SLACK))[:, None], ahead, at)
    first |= keeps | fired | struck | sees
    held = sees | keeps | fired | struck | (now - know.last_seen < KEEPS_AIM - _SLACK)
    walled, wall_at, stood_since, view_checked, reloading = _view_wall(obs, facts, state, live, held)
    at, until = jnp.where(walled[:, None], wall_at, at), jnp.where(walled, now + VIEW_LOOK, until)
    first |= walled
    return _Look(
        jnp.where(sees[:, None], state.look_at, at),
        jnp.where(sees, now + KEEPS_AIM, until),
        first,
        stood_since,
        view_checked,
        reloading,
    )


def _learn(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    foes: Any,
    live: Any,
) -> _Knowledge:
    now, agents = obs.time, obs.positions.shape[0]
    seen = obs.enemies & live[:, None] & foes[None, :]
    keep = foes[None, :] & live[:, None] & (now - state.known_at <= FORGET + _SLACK)
    known_at = jnp.where(keep, state.known_at, -jnp.inf)
    # A bot that stands where it last knew an enemy and does not see them has nothing left to follow.
    gone = (state.mode == COMBAT)[:, None] & (obs.nav_area[:, None] == state.where) & ~seen
    gone &= (now - state.last_seen >= CHASE_AFTER - _SLACK)[:, None]
    known_at = jnp.where(gone, -jnp.inf, known_at)

    # The steps of an enemy are news for a bot that knows one and does not fire, and a shot it hears for one that sees
    # an enemy or whose area could see the shooter's. A hit is news from any distance.
    shots, steps = _sounds(obs, facts, state, settings, foes)
    steps &= (~jnp.isneginf(known_at).all(axis=1) & ~(facts.shot_time[obs.players] > state.time))[:, None]
    open_to = _bit(tables.sees, _row(tables, obs.nav_area)[:, None], _row(tables, facts.agent_area)[None, :])
    shots &= seen.any(axis=1)[:, None] | open_to | (obs.nav_area[:, None] == facts.agent_area[None, :])
    news = (_struck(obs, facts, state, foes, live) | steps | shots) & live[:, None] & foes[None, :]
    where = jnp.where(seen | news, facts.agent_area[None, :], state.where)
    where_at = jnp.where((seen | news)[..., None], obs.positions[None, :], state.where_at)
    known_at = jnp.where(seen | news, now, known_at)

    last_seen = jnp.where(seen.any(axis=1), now, state.last_seen)
    passed = jnp.where(jnp.isnan(state.time), 0.0, now - state.time)
    seen_for = jnp.where(jnp.isneginf(known_at), 0.0, state.seen_for + jnp.where(seen, passed, 0.0))
    return _Knowledge(
        known_at,
        seen_for,
        where.astype(jnp.int32).reshape(-1, agents),
        where_at.astype(jnp.float32),
        jnp.where(seen, now, state.seen_at),
        last_seen,
    )


class _Engaged(NamedTuple):
    """The fields of `StockState` that lead from the sight of an enemy to an attack."""

    primary: Any
    foe: Any
    foe_at: Any
    foe_line: Any
    foe_seen: Any
    chased: Any
    ask_at: Any
    turn_until: Any
    attack_at: Any
    chase_at: Any
    view_since: Any


def _menace(obs: TeamObservations, facts: StockFacts, seen: Any) -> tuple[Any, Any]:
    """How bad each enemy is for each bot (P x A), whether it sees them (`seen`) or not, and which enemies fire at
    it."""
    at, own = obs.positions, obs.positions[obs.players]
    away = jnp.sqrt(obs.squared_distance)
    line = own[:, None, :2] - at[None, :, :2]
    # The game asks for the half in front of the enemy's eyes. An agent without a body of its own faces who aims at it.
    front = line[..., 0] * jnp.cos(facts.agent_body) + line[..., 1] * jnp.sin(facts.agent_body) > 0.0
    faces = jnp.isnan(facts.agent_body)[None, :] | front
    fires = faces & (obs.time - facts.shot_time < MENACE_SHOT)[None, :]
    ranges = jnp.asarray(RIFLE_RANGES) if facts.gun_attacks is None else facts.gun_attacks
    desired, longest = ranges[..., 1], ranges[..., 2]
    near = MENACE_NEAR * (1.0 - jnp.clip(away / MENACE_WITHIN, 0.0, 1.0))
    fits = MENACE_RANGE * (1.0 - jnp.clip(jnp.abs(away - desired) / (longest - desired), 0.0, 1.0))
    open_to = seen | facts.agent_open
    fits = jnp.nan_to_num(fits)  # an agent without a gun has no such distance
    danger = MENACE_FIRES * fires + jnp.where(near > MENACE_NEAR / 4.0, MENACE_STEP, -MENACE_STEP)
    danger = danger + MENACE_STEP * (faces.astype(jnp.float32) + open_to + seen + (fits > MENACE_FITS))
    danger = jnp.minimum(danger, MENACE_MOST)
    fire, lines = MENACE_SHARES
    return near + fits + faces + danger * (1.0 + fire * fires + lines * open_to), fires


def _exchanges(obs: TeamObservations, state: StockState, fires: Any, foe: Any, other: Any) -> Any:
    """Whether each fight takes the enemy `other` for its own one, `foe`, when it asks. `fires` (P x A): who fires at
    the bot."""
    mine = jnp.arange(foe.shape[0])
    far = jnp.sqrt(obs.squared_distance[mine, foe]) > FOE_FAR
    return ~state.foe_line | (~fires[mine, foe] & (far | fires[mine, other])) | (obs.time - state.foe_at > FOE_STALE)


def _breaks(menace: Any, view: Any, view_since: Any, now: Any) -> Any:
    """Whether each bot has had the worst of the enemies in its `view` (P x A) there for longer than
    `SUPPRESS_BREAK`."""
    mine, worst = jnp.arange(view.shape[0]), jnp.where(view, menace, -jnp.inf).argmax(axis=1)
    return view[mine, worst] & (now - view_since[mine, worst] > SUPPRESS_BREAK + _SLACK)


def _chase_from(state: StockState, now: Any, *, begins: Any, new: Any, line: Any, recent: Any) -> Any:
    """From when on each fight goes after its enemy: later only for a `new` one to whom there is no `line`. What ran
    above the fight, an attack or a throw say, lets it go at once when it is over, if the bot saw that enemy lately
    (`recent`)."""
    ran = state.attacks | (state.chased >= 0) | jnp.isfinite(state.suppress_until) | jnp.isfinite(state.cover_until)
    ran |= jnp.isfinite(state.flee_until)
    for over in (state.throw_until, state.rocket_busy):
        ran |= (state.time < over - _SLACK) & (over - _SLACK <= now)
    waits = jnp.where(new & ~line, now + CHASE_AFTER, jnp.where(begins, -jnp.inf, state.chase_at))
    return jnp.where(recent & ran, -jnp.inf, waits)


def _engage(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    know: _Knowledge,
    seen: Any,
    fights: Any,
    afraid: Any,
) -> tuple[Any, Any, Any, Any, Any, _Engaged]:
    """Which bots begin an attack on the enemy that they fight now, which go on with theirs because they saw that enemy
    a moment ago, whose fight decides anew, which begin to fire at the place where they lost it, which have had the
    worst enemy in their sight there for long enough to end such fire, and what they keep. `seen` (P x A): the enemies
    each sees; `afraid`: too aroused for a chase or such fire, which the fight asks about first."""
    now, mine = obs.time, jnp.arange(fights.shape[0])
    # Each bot's own phase of the timers.
    phase = obs.players * 0.618034
    picks = ~(jnp.floor(now / THREAT_EVERY + phase) <= jnp.floor(state.time / THREAT_EVERY + phase))
    known_for = now - jnp.where(jnp.isnan(state.known_since), now, state.known_since)
    known = ~jnp.isneginf(know.known_at) & (known_for >= settings.recognise[..., None] - _SLACK) & fights[:, None]
    menace, fires = _menace(obs, facts, seen)
    first = jnp.where(known.any(axis=1), jnp.where(known, menace, -jnp.inf).argmax(axis=1), -1)
    keeps = (state.primary >= 0) & known[mine, jnp.maximum(state.primary, 0)]
    primary = jnp.where(keeps & ~picks, state.primary, first).astype(jnp.int32)

    # A fight ends with its enemy. The next one begins in the next think, and asks in the one after that. A bot with a
    # task ends that one first.
    old = jnp.maximum(state.foe, 0)
    goes_on = (state.foe >= 0) & known[mine, old]
    begins = ~goes_on & (primary >= 0)
    attacks = goes_on & state.attacks & (seen[mine, old] | (now - state.foe_seen < KEEPS_AIM - _SLACK))
    chased = jnp.where(goes_on, state.chased, -1)
    suppresses = now < state.suppress_until - _SLACK
    free = goes_on & ~attacks & (chased < 0) & ~suppresses

    # The enemy it fights. Somebody who comes into view or leaves it asks, too.
    view_since = jnp.where(seen, jnp.where(jnp.isnan(state.view_since), now, state.view_since), jnp.nan)
    changes = (seen == jnp.isnan(state.view_since)).any(axis=1)
    asks = goes_on & (free | changes) & (now - state.foe_at >= FOE_EVERY - _SLACK)
    other = _exchanges(obs, state, fires, old, jnp.maximum(primary, 0))
    foe = jnp.where(begins | (asks & other & (primary >= 0)), primary, jnp.where(goes_on, state.foe, -1))
    who, renews = jnp.maximum(foe, 0), begins | asks
    foe_at = jnp.where(renews, now, state.foe_at)
    foe_line = jnp.where(renews, seen[mine, who] | facts.agent_open[mine, who], state.foe_line)
    sees = (foe >= 0) & seen[mine, who]
    foe_seen = jnp.where(foe >= 0, know.seen_at[mine, who], -jnp.inf)
    recent = goes_on & (now - foe_seen < CHASE_RECENT - _SLACK)
    chase_at = _chase_from(state, now, begins=begins, new=foe != state.foe, line=foe_line, recent=recent)

    # A chase ends when it asks and sees its enemy, or has another one, and where it leads to. It asks for no look at
    # them: the fight does not run while it chases. A look that the fight asked for just before runs to its end.
    asked = (chased >= 0) & (now >= state.ask_at - _SLACK)
    ends = asked & (sees | (foe != chased))
    ends |= (chased >= 0) & (obs.nav_area == know.where[mine, jnp.maximum(chased, 0)])
    chased = jnp.where(ends, -1, chased)
    wait = jnp.where(state.mode == IDLE, THINK, 2.0 * THINK)
    ask_at = jnp.where(begins, now + wait, jnp.where(ends, now + THINK, state.ask_at))
    ask_at = jnp.where(asked & ~ends, jnp.maximum(ask_at + CHASE_ASKS, now), ask_at)
    due = free & (chased < 0) & (now >= ask_at - _SLACK)
    strikes = due & sees
    turn_until = jnp.where(foe == state.foe, state.turn_until, -jnp.inf)
    turn_until = jnp.where(due & ~sees & foe_line, now + FIGHT_TURNS, turn_until)
    # A bot on its way to cover does neither, nor one that is too aroused.
    lost = due & ~sees & ~afraid & jnp.isneginf(state.cover_until)
    just = known_for[mine, who] < JUST_KNOWN - _SLACK
    suppressed = lost & ~just & _may_suppress(obs, facts, settings, know, who)
    leaves = lost & (just | (~suppressed & (now >= chase_at - _SLACK)))
    chased = jnp.where(leaves, foe, chased).astype(jnp.int32)
    ask_at = jnp.where(leaves, now + THINK, jnp.where(due, jnp.maximum(ask_at + FIGHT_ASKS, now), ask_at))
    attack_at = jnp.where(strikes, now, state.attack_at)
    foe = foe.astype(jnp.int32)
    new = _Engaged(
        primary, foe, foe_at, foe_line, foe_seen, chased, ask_at, turn_until, attack_at, chase_at, view_since
    )
    return strikes, attacks, due, suppressed, _breaks(menace, seen & known, view_since, now), new


class _Lost(NamedTuple):
    """The fields of `StockState` for the enemy a bot lost."""

    lost_who: Any
    known_since: Any
    suppress_until: Any
    suppress_from: Any


def _loaded(obs: TeamObservations) -> tuple[Any, Any]:
    """The share of its magazine each bot has left, and whether its gun can go on firing."""
    share = jnp.ones(obs.alive.shape[0])
    if obs.ammo_estimate is not None and obs.magazine_size is not None:
        share = jnp.round(obs.ammo_estimate) / obs.magazine_size
    loaded = share >= LOW_ROUNDS
    return share, loaded if obs.reloading is None else loaded & ~obs.reloading


def _may_suppress(obs: TeamObservations, facts: StockFacts, settings: StockSettings, know: _Knowledge, who: Any) -> Any:
    """Whether each bot may fire at the place where it lost the enemy `who` of its fight
    (`CINSNextBot::ShouldSuppressThreat`)."""
    mine = jnp.arange(who.shape[0])
    share, loaded = _loaded(obs)
    ago, hip = obs.time - know.seen_at[mine, who], facts.gun_suppresses[obs.players]
    away = jnp.sqrt(obs.squared_distance[mine, who])
    may = loaded & ~jnp.isnan(hip) & (know.seen_for[mine, who] >= settings.suppress_seen - _SLACK)
    may &= (ago >= CALM - _SLACK) | (away >= hip)
    return may & ((ago < settings.suppress_for - _SLACK) | (share < LAST_ROUNDS))


def _suppress(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    know: _Knowledge,
    begins: Any,
    breaks: Any,
    foe: Any,
    paused: Any,
    ends: Any,
    key: Any,
) -> tuple[Any, Any, _Lost]:
    """The place each bot fires at without its enemy in sight (P x 3, NaN for none) and how many degrees its aim swings
    off it (P x 2, yaw and pitch). `begins`: its fight asks for it now, about the enemy `foe`; `breaks`: it has seen
    another one for long enough (both of `_engage`). `paused`: a throw, a rocket or the run from a grenade has it, after
    which the fire goes on until its time is over. `ends`: something ends that fire."""
    now, count = obs.time, obs.alive.shape[0]
    seen = obs.enemies & facts.agent_alive[None, :] & obs.alive[:, None]
    nearest = jnp.where(seen, obs.squared_distance, jnp.inf).argmin(axis=1)
    who = jnp.where(seen.any(axis=1), nearest, state.lost_who).astype(jnp.int32)
    unknown = jnp.isneginf(know.known_at)
    known_since = jnp.where(unknown, jnp.nan, jnp.where(jnp.isnan(state.known_since), now, state.known_since))
    loaded = _loaded(obs)[1]
    wants = begins & loaded & ~paused & ~ends
    draws = jax.random.uniform(jax.random.fold_in(key, 3), (3, count))
    going = (now < state.suppress_until - _SLACK) & obs.alive & obs.active & loaded
    going &= ~breaks & ~ends
    until = jnp.where(
        going, state.suppress_until, jnp.where(wants, now + _between(SUPPRESS_SECONDS, draws[0]), -jnp.inf)
    )
    fires = (going | wants) & ~paused
    # While it fires the place stays the one it began with.
    lost_at = know.where_at[jnp.arange(count), jnp.maximum(foe, 0)]
    at = jnp.where(going[:, None], state.suppress_from, lost_at)
    (side, turn), (up, nod) = SWING
    noise = SWING_NOISE * (2.0 * draws[1:] - 1.0)
    swing = jnp.stack([side * jnp.sin(turn * now) + noise[0], up * jnp.cos(nod * now) + noise[1]], axis=-1)
    off = jnp.degrees(
        jnp.arctan(swing / jnp.maximum(jnp.linalg.norm(at - obs.positions[obs.players], axis=-1), 1.0)[:, None])
    )
    return (
        jnp.where(fires[:, None], at, jnp.nan),
        off,
        _Lost(who, known_since, until, at),
    )


def _row(tables: StockTables, area: Any) -> Any:
    """The row of each area id in the tables."""
    return jnp.clip(jnp.searchsorted(tables.ids, area, method="scan_unrolled"), 0, tables.ids.shape[0] - 1)


def _bit(packed: Any, row: Any, column: Any) -> Any:
    """Whether the packed matrix has the bit of each row and column."""
    return (packed[row, column >> 3] & (0x80 >> (column & 7)).astype(jnp.uint8)) != 0


def _hiding_spot(tables: StockTables, obs: TeamObservations, enemy_at: Any) -> Any:
    """The cover each bot runs to (P, -1 for none): the farthest of its listed spots that is no farther than its enemy.
    `enemy_at` (P) is the area each bot last knew its enemy in, -1 for no enemy: then the farthest of all."""
    near = tables.cover[_row(tables, obs.nav_area)]
    column, here = _row(tables, near), obs.positions[obs.players]
    spots = jnp.where(near >= 0, tables.spot_counts[column], 0)
    listed = (near >= 0) & (jnp.cumsum(spots, axis=1) - spots <= COVER_LISTED)
    away = jnp.linalg.norm(tables.centers[column] - here[:, None], axis=-1)
    threat = jnp.linalg.norm(tables.centers[_row(tables, enemy_at)] - here, axis=-1)
    fits = listed & (away <= jnp.where(enemy_at < 0, jnp.inf, threat)[:, None])
    mine, best = jnp.arange(near.shape[0]), jnp.where(fits, away, -jnp.inf).argmax(axis=1)
    before = jnp.where(listed & (away > away[mine, best][:, None]), spots, 0).sum(axis=1)
    return jnp.where(fits.any(axis=1) & (before < COVER_TRIES), near[mine, best], -1).astype(jnp.int32)


def _way_off(tables: StockTables, obs: TeamObservations, enemy: Any) -> Any:
    """Where each bot without cover runs from its `enemy` (P x 3): an area, -1 where it can go nowhere."""
    ends = tables.retreat[_row(tables, obs.nav_area)]
    away = jnp.linalg.norm(tables.centers[_row(tables, ends)] - enemy[:, None], axis=-1)
    best = jnp.where(ends >= 0, away, -jnp.inf).argmax(axis=1)
    return ends[jnp.arange(ends.shape[0]), best].astype(jnp.int32)


def _flee(
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    settings: StockSettings,
    spot: Any,
) -> tuple[Any, Any, Any]:
    """Which grenades and charges on the ground each bot has in view since when, where it runs to from one of them (P,
    -1 for nowhere), and until when. It decides once for each time one comes into view."""
    now, live = obs.time, obs.alive & obs.active
    since = jnp.where(live[:, None] & facts.danger_seen, jnp.minimum(state.danger_since, now), jnp.inf)
    before = jnp.where(jnp.isnan(state.time), -jnp.inf, state.time)
    # Each bot's own time, by its arousal.
    recognise = jnp.asarray(settings.recognise)[..., None] - _SLACK
    knows = now - since >= recognise
    new = knows & ~(before - state.danger_since >= recognise)
    runs = (new & (facts.danger_away < FLEE_WITHIN)).any(axis=1)
    going = live & (now < state.flee_until - _SLACK) & (obs.nav_area != state.flee_to)
    to = jnp.where(runs, spot, jnp.where(going, state.flee_to, -1))
    until = jnp.where(runs, now + COVER_FOR, jnp.where(going, state.flee_until, -jnp.inf))
    return since, to.astype(jnp.int32), jnp.where(to >= 0, until, -jnp.inf)


def _take_cover(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations, state: StockState, fights: Any, spot: Any, way_off: Any, unseen: Any
) -> tuple[Any, Any, Any, Any]:
    """Where each bot goes to reload (P, -1 for nowhere), until when, who reloads now, and who runs off for want of
    cover. `spot` and `way_off` (P): its cover now, and where it runs without one. `unseen`: its fight sees no enemy and
    nothing of it is under way."""
    now = obs.time
    rounds = jnp.round(obs.ammo_estimate)
    some = obs.alive & obs.active & (obs.magazines > 0)
    low = some & (rounds < LOW_ROUNDS * obs.magazine_size)
    soon = some & (rounds < UNSEEN_LOW_ROUNDS * obs.magazine_size)
    going = soon & (state.cover_until > -jnp.inf)
    # A throw under way ends first.
    starts = (low | (soon & unseen)) & ~going & fights & ~obs.reloading & (now >= state.throw_until - _SLACK)
    # Above the lower limit a bot reloads where it stands if that is its cover, and else retreats without one.
    early = starts & ~low
    stays = early & (spot == obs.nav_area)
    runs_off = jnp.where(starts, jnp.where(early, ~stays, spot < 0), going & state.runs_off)
    cover = jnp.where(starts, jnp.where(runs_off, way_off, spot), jnp.where(going, state.cover, -1)).astype(jnp.int32)
    lasts = jnp.where(runs_off, RETREAT_FOR, COVER_FOR)
    until = jnp.where(starts, now + lasts, jnp.where(going, state.cover_until, -jnp.inf))
    ready = (cover < 0) | (obs.nav_area == cover) | (now >= until - _SLACK)
    return cover, until, (starts | going) & ready & ~obs.reloading, runs_off


def _scared(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    state: StockState,
    arousal: Any,
    fights: Any,
    keeps: Any,
    strikes: Any,
    asks: Any,
    spot: Any,
    way_off: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Which bots attack, which are too aroused for that and retreat, where those go (P, -1 for nowhere) until when, and
    which of them run off for want of cover. `keeps`: an attack under way still has its enemy; `strikes`: one can begin
    now; `asks`: the fight decides anew, which it does not while a chase or the fire at a lost enemy's place runs above
    it; `spot` and `way_off`: as in `_take_cover`."""
    now = obs.time
    going = state.scared & obs.alive & obs.active & (state.cover >= 0)
    keeps_spot = going & ~state.runs_off & (now < state.cover_until - (COVER_FOR - SPOT_KEPT) - _SLACK)
    going &= (obs.nav_area != state.cover) & (now < state.cover_until - _SLACK)
    attacks = fights & state.attacks & keeps
    afraid = fights & ~attacks & ~going & (asks | state.scared) & (arousal >= SCARED)
    # A bot that arrived asks again, and gets the same spot for a while.
    stays = going | (afraid & keeps_spot)
    runs_off = jnp.where(stays, state.runs_off, afraid & (spot < 0))
    to = jnp.where(stays, state.cover, jnp.where(afraid, jnp.where(runs_off, way_off, spot), -1))
    until = jnp.where(stays, state.cover_until, now + jnp.where(runs_off, RETREAT_FOR, COVER_FOR))
    until = jnp.where(to >= 0, until, -jnp.inf)
    return attacks | (fights & strikes & ~afraid & ~going), afraid | going, to.astype(jnp.int32), until, runs_off


# What a bot does in an attack: nothing yet, walks to its firing position, fires from there, advances, fires where it
# is, has done all that; and, after it lost its enemy, walks to such a position.
NO_FIGHT, INTO_COVER, FROM_COVER, ADVANCE, PLACE, OVER, SEARCH = range(7)


def _is_still(obs: TeamObservations, state: StockState) -> Any:
    """Whether each bot lives and neither moved nor reloads since the last call."""
    gone = jnp.linalg.norm(obs.positions[obs.players] - state.positions[obs.players], axis=1)
    still = obs.alive & (gone <= jnp.nan_to_num(obs.time - state.time) * STILL_UNDER)
    if obs.reloading is not None:
        still &= ~obs.reloading
    return still


def _still_since(obs: TeamObservations, state: StockState) -> Any:
    """Since when each bot hasn't moved or reloaded."""
    return jnp.where(_is_still(obs, state), state.still_since, obs.time)


def _idle_kill(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables, obs: TeamObservations, facts: StockFacts, state: StockState, foes: Any, busy: Any
) -> tuple[Any, Any]:
    """Since when each bot is idle, and whether the game kills it now (`CINSNextBot::UpdateIdleStatus`, 0x738130,
    and `CINSBotMainAction::Update`, 0x743aa0). `busy`: it shoots, starts an action, has come to life or holds a place
    that it guards, each of which ends its idle time. It dies only where no living enemy's area potentially sees its
    own (`CNavArea::IsPotentiallyVisibleToTeam`, 0x4af7c0)."""
    since = jnp.where(_is_still(obs, state) & ~busy, state.idle_since, obs.time)
    mine, theirs = obs.nav_area[:, None], facts.agent_area[None, :]
    open_to = _bit(tables.sees, _row(tables, mine), _row(tables, theirs)) | (mine == theirs)
    unseen = ~(open_to & foes[None, :]).any(axis=1)
    return since, obs.alive & obs.active & (obs.nav_area >= 0) & (obs.time - since > IDLE_KILL) & unseen


def _firing_position(
    tables: StockTables, obs: TeamObservations, facts: StockFacts, enemy: Any, enemy_at: Any, *, ahead: bool
) -> Any:
    """The area of each bot's firing position against its `enemy` (P x 3, in the area `enemy_at`), -1 for none. With
    `ahead` it is the farthest that fits of the listed spots in front of the bot, else of those in any direction."""
    here = obs.positions[obs.players]
    near = tables.cover[_row(tables, obs.nav_area)]
    column = _row(tables, near)
    spots_in = jnp.where(near >= 0, tables.spot_counts[column], 0)
    listed = (near >= 0) & (jnp.cumsum(spots_in, axis=1) - spots_in <= COVER_LISTED)
    spots = tables.centers[column]
    way, line = spots - here[:, None], enemy - here
    away, threat = jnp.linalg.norm(way, axis=-1), jnp.linalg.norm(line, axis=-1)
    # The view of a player that no motor turns leads to its enemy.
    view = bearings(line)
    if facts.view is not None:
        view = jnp.where(jnp.isnan(facts.view), view, facts.view)
    view = _directions(view)
    front = listed & (((way * view[:, None]).sum(axis=-1) > SPOT_AHEAD) | (not ahead))
    fits = front & (away < threat[:, None])
    fits &= (way * line[:, None]).sum(axis=-1) >= ATTACK_CONE * away * threat[:, None]
    fits &= _bit(tables.sees, column, _row(tables, enemy_at)[:, None])
    fits &= (tables.covers[column] & cover_direction(enemy[:, None] - spots)) != 0
    mates = jnp.linalg.norm(spots[:, :, None] - here[None, None], axis=-1) < SPOT_FREE
    fits &= ~(mates & obs.alive & ~jnp.eye(here.shape[0], dtype=jnp.bool_)[:, None]).any(axis=-1)
    fits &= (enemy_at >= 0)[:, None]
    # The bot tries the farthest first, and only so many.
    mine, best = jnp.arange(near.shape[0]), jnp.where(fits, away, -jnp.inf).argmax(axis=1)
    before = jnp.where(front & (away > away[mine, best][:, None]), spots_in, 0).sum(axis=1)
    return jnp.where(fits.any(axis=1) & (before < COVER_TRIES), near[mine, best], -1).astype(jnp.int32)


class _Fight(NamedTuple):
    """The fields of `StockState` that an attack keeps."""

    fight: Any
    fight_at: Any
    fight_until: Any
    fight_low: Any
    fight_from: Any
    fight_leg: Any
    post: Any
    post_until: Any
    still_since: Any


class _Moves(NamedTuple):
    """What an attack asks of each bot: the area it goes to (-1: stands), whether it sprints there, whether it fires no
    shot, and its stance (-1: that of its fight)."""

    area: Any
    sprints: Any
    holds: Any
    stance: Any


def _fight(  # noqa: PLR0915 - one decision, in the engine's order
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    *,
    fights: Any,
    attacks: Any,
    begins: Any,
    sees: Any,
    enemy: Any,
    enemy_at: Any,
    still_since: Any,
    posture: Any,
    stage: Any,
    key: jax.Array,
) -> tuple[_Fight, _Moves]:
    """How each bot that `fights`, with nothing else to do first, moves against its `enemy` (P x 3, in the area
    `enemy_at`). `attacks`: in an attack, which `begins` now. `posture`: the stance of its fight in place."""
    now, here = obs.time, obs.positions[obs.players]
    draws = jax.random.uniform(jax.random.fold_in(key, 6), (2, fights.shape[0]))
    ranges = jnp.asarray(RIFLE_RANGES) if facts.gun_attacks is None else facts.gun_attacks[obs.players]
    guns = jnp.asarray(RIFLE_MOVES) if facts.gun_moves is None else facts.gun_moves[obs.players]
    share, dashes, sets_out, stops = (guns[..., i] for i in range(4))
    away, desired = jnp.linalg.norm(enemy - here, axis=1), ranges[..., 1]
    far = away > desired
    # Each bot's own phase of the timers.
    legs, asks = (
        jnp.floor(now / every + obs.players * 0.618034) > jnp.floor(state.time / every + obs.players * 0.618034)
        for every in (LEG_EVERY, PLACE_ASKS)
    )
    suppressed = jnp.zeros_like(fights) if obs.suppression is None else obs.suppression > SUPPRESSED

    attacks, begins = attacks & fights, begins & fights
    was = jnp.where(attacks & ~begins, state.fight, NO_FIGHT)
    begins |= attacks & ((was == NO_FIGHT) | (was == SEARCH))
    searches = fights & ~attacks & ~sees
    # It gets the position that it chose last for a while, without a new test (`CINSNextBot::GetAttackCover`).
    keeps = (state.post >= 0) & (now < state.post_until - _SLACK)
    front = jnp.where(keeps, state.post, _firing_position(tables, obs, facts, enemy, enemy_at, ahead=True))
    spot = jnp.where(front < 0, _firing_position(tables, obs, facts, enemy, enemy_at, ahead=False), front)
    at = jnp.where(begins, front, jnp.where(searches, spot, state.fight_at))
    finds = ((begins & (front >= 0)) | (searches & (spot >= 0))) & ~keeps
    post, post_until = jnp.where(finds, at, state.post), jnp.where(finds, now + SPOT_KEPT, state.post_until)
    first = jnp.where(front >= 0, INTO_COVER, jnp.where(far & (sets_out > 0), ADVANCE, PLACE))
    fight = jnp.where(begins, first, jnp.where(searches, SEARCH, was))
    still_since = jnp.where(begins, now, still_since)

    there = obs.nav_area == at
    arrives = (fight == INTO_COVER) & there
    fight = jnp.where((fight == INTO_COVER) & ~there & (now - still_since > WAY_STANDS), OVER, fight)
    fight = jnp.where(arrives, FROM_COVER, fight)
    fight = jnp.where((fight == ADVANCE) & (away < LEG_ENDS) & (stops > 0), PLACE, fight)
    places = (fight == PLACE) & (begins | (was != PLACE))
    fight = jnp.where((fight == PLACE) & ~places & (now >= state.fight_until - _SLACK), OVER, fight)
    fight = jnp.where((fight == PLACE) & ~places & ~sees & asks, ADVANCE, fight)

    # At its position it changes its posture.
    low = jnp.where(arrives, now, state.fight_low)
    turns = (fight == FROM_COVER) & ~arrives & (now >= state.fight_until - _SLACK)
    clear = sees | _bit(tables.sees, _row(tables, obs.nav_area), _row(tables, enemy_at))
    rises = turns & ~jnp.isinf(low) & clear & ~suppressed
    low = jnp.where(rises, jnp.inf, jnp.where(turns & jnp.isinf(low), now, low))
    fight = jnp.where((fight == FROM_COVER) & (now - low > COVER_LOW), OVER, fight)

    until = jnp.where(places, now + _between(IN_PLACE, draws[0]), state.fight_until)
    until = jnp.where(arrives, now + COVER_FIRST, until)
    until = jnp.where(turns, now + _between(COVER_POSTURE, draws[1]), until)

    # An advance: the next leg begins at once without the enemy in sight, and else after the last one.
    gone = jnp.linalg.norm(here[:, :2] - state.fight_from, axis=1) >= state.fight_leg
    starts = (fight == ADVANCE) & ((begins | (was != ADVANCE)) | (legs & (gone | ~sees)))
    leg = jnp.where(starts, jnp.where(far, desired, share * away), state.fight_leg)
    origin = jnp.where(starts[:, None], here[:, :2], state.fight_from)
    walks = (fight == ADVANCE) & (starts | ~gone) & (leg > 0) & _goes_to(tables, stage, enemy_at)

    to_spot = ((fight == INTO_COVER) | (fight == SEARCH)) & (at >= 0) & ~there
    area = jnp.where(to_spot, at, jnp.where(walks, enemy_at, -1))
    dash = (fight == ADVANCE) & (dashes > 0) & far
    stance = jnp.where(fight == FROM_COVER, jnp.where(jnp.isinf(low), 0, _CROUCH), -1)
    # Within the desired range a bot with a rifle keeps its posture on the way, one that dashes beyond it stands.
    stance = jnp.where(fight == ADVANCE, jnp.where(far | (dashes > 0), 0, posture), stance)
    moves = _Moves(
        area.astype(jnp.int32),
        ((fight == INTO_COVER) & (far | ~sees)) | dash,
        ((fight == INTO_COVER) & far) | dash | (fight == OVER),
        jnp.where(fight == INTO_COVER, 0, stance),
    )
    kept = (post.astype(jnp.int32), post_until)
    new = _Fight(fight.astype(jnp.int8), at.astype(jnp.int32), until, low, origin, leg, *kept, still_since)
    return new, moves


class _Walk(NamedTuple):
    """The fields of `StockState` for the walk under way."""

    walk_to: Any
    walk_rank: Any
    walk_leg: Any


def _path_turns(now: Any, since: Any, bots: Any, count: int) -> Any:
    """Which of `count` bots had their turn for a new path after `since` and up to `now`, all of them with `since` NaN:
    before a round starts every bot had one. `bots`: how many there are."""
    ahead = jnp.arange(count) * PATH_EVERY / (bots + 1)
    return ~(jnp.floor((now - ahead + _SLACK) / PATH_EVERY) <= jnp.floor((since - ahead + _SLACK) / PATH_EVERY))


def _walk(
    state: StockState,
    here: Any,
    position: Any,
    *,
    asks: Any,
    rank: Any,
    leg: Any,
    fight: _Fight,
    ends: Any,
    turn: Any = True,
) -> _Walk:
    """The walk each bot is on. `asks`: the area it is asked to go to now (-1: none), with its `rank`, for `leg` units
    from `fight_from` of `fight`. `ends`: something ends the walk under way before that. `here`: the area it is in.
    `turn`: its legs can find the path to another place now."""
    gone = jnp.linalg.norm(position[:, :2] - state.fight_from, axis=1) >= state.walk_leg
    under_way = (state.walk_to >= 0) & (state.walk_to != here) & ~gone & ~ends
    takes = (asks >= 0) & (asks != here) & (~under_way | (rank >= state.walk_rank))
    takes &= turn | ((state.walk_to >= 0) & (asks == state.walk_to))  # it has the path there already
    # A leg is measured from where the last advance began: a new advance takes the place of the old leg.
    under_way &= jnp.isinf(state.walk_leg) | (fight.fight_from == state.fight_from).all(axis=1)
    return _Walk(
        jnp.where(takes, asks, jnp.where(under_way, state.walk_to, -1)).astype(jnp.int32),
        jnp.where(takes, rank, state.walk_rank).astype(jnp.int8),
        jnp.where(takes, leg, state.walk_leg),
    )


class _Throws(NamedTuple):
    """The throws of this call (`kind` and `area`, -1 for none) and the `StockState` fields of the same names."""

    named: Any
    named_at: Any
    named_until: Any
    thrown: Any
    point_at: Any
    death_area: Any
    death_load: Any
    death_at: Any
    think_at: Any
    tries: Any
    throw_at: Any
    throw_until: Any


@functools.cache
def _throw_seconds() -> tuple[float, ...]:
    """The seconds from the press until a grenade of each kind leaves the hand of a stock bot
    (`mapgen.sim.throwtimes`)."""
    times = [throwtimes.of(None, kind) for kind in ALL_KINDS]
    return tuple(0.0 if of is None else float(of.release(0, BOT_PRIME_RATE, STOCK_PRESS_SECONDS)) for of in times)


def _killers_places(obs: TeamObservations, facts: StockFacts, state: StockState) -> tuple[Any, Any, tuple[Any, ...]]:
    """The areas of the killers that the bots which just died name for smoke and for what a lost enemy gets (P, -1 for
    none), and `death_area`, `death_load` and `death_at`."""
    now = obs.time
    died = ~facts.agent_alive[obs.players] & ~jnp.isinf(state.alive_since[obs.players])
    there = state.death_area[None, :] == obs.nav_area[:, None]
    load = jnp.where(there, state.death_load - DEATH_FALLS * (now - state.death_at), 0.0).max(axis=1, initial=0.0)
    marks = (
        jnp.where(died, obs.nav_area, state.death_area).astype(jnp.int32),
        jnp.where(died, jnp.minimum(load + DEATH_ADDS, 1.0), state.death_load),
        jnp.where(died, now, state.death_at),
    )
    if facts.killed_by is None:
        nobody = jnp.full(died.shape, -1, jnp.int32)
        return nobody, nobody, marks
    killer = jnp.maximum(facts.killed_by, 0)
    names = died & (facts.killed_by >= 0) & facts.agent_alive[killer]
    place, (smokes, burns) = facts.agent_area[killer], DEATH_NAMES
    smoked = jnp.where(names & (load > smokes), place, -1)
    return smoked, jnp.where(names & (load <= smokes) & (load > burns), place, -1), marks


def _reachable(  # noqa: PLR0917 - the pieces of one call
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    looks: Any,
    fits: Any,
    ages: Any,
    middles: Any,
    radius: Any,
) -> tuple[Any, Any, Any, Any]:
    """On a map with walls: which bot (P) throws now, at which place, the point and the seconds of the flight (P x 4),
    and `StockState.tries`. `fits` and `ages` (P x N) say which of the places round `middles` with `radius` each bot
    could throw at, and since when they are named. A look goes on over the next decisions until a place is in reach or
    none is left."""
    count = looks.shape[0]
    assert facts.walls is not None
    tried = jnp.maximum(state.tries, 0)
    asks = looks & (fits.sum(axis=1) > tried)
    _, bots = jax.lax.top_k(jnp.where(asks, -state.think_at, -jnp.inf), min(TOSSES, count))
    places = jnp.take_along_axis(jnp.argsort(ages[bots], axis=1), tried[bots][:, None], axis=1)[:, 0]
    agents = facts.agent_alive.shape[0]
    others = facts.agent_alive & (jnp.arange(agents) != obs.players[bots][:, None])
    reach, points, seconds = jax.vmap(toss, in_axes=(None, 0, 0, 0, 0, None, None))(
        facts.walls,
        facts.agent_eyes[obs.players[bots]],
        middles[places],
        radius[places],
        others,
        obs.positions,
        facts.agent_eyes[:, 2] + OVER_EYE,
    )
    reach &= asks[bots]
    # Of the bots that take the same place the first throws.
    good = reach & ~jnp.tril(reach[None, :] & (places[:, None] == places[None, :]), -1).any(axis=1)
    throws = jnp.zeros(count, jnp.bool_).at[bots].set(good)
    which = jnp.zeros(count, places.dtype).at[bots].set(places)
    found = jnp.where(good[:, None], jnp.concatenate([points, seconds[:, None]], axis=1), jnp.nan)
    at = jnp.full((count, 4), jnp.nan, jnp.float32).at[bots].set(found.astype(jnp.float32))
    tried = tried.at[bots].add((asks[bots] & ~reach).astype(tried.dtype))
    goes_on = looks & ~throws & (fits.sum(axis=1) > tried)
    return throws, which, at, jnp.where(goes_on, tried, -1).astype(jnp.int32)


def _throw(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    stage: Any,
    lost: Any,
    lost_at: Any,
    looks: Any,
    key: Any,
) -> tuple[Any, Any, Any, _Throws]:
    """The kind and the area of each bot's throw, -1 for none, and its point with the seconds of the flight (P x 4, NaN
    on a map without walls). `lost` (P) is the area each bot names for its lost enemy, -1 for none, and `lost_at` (P x
    3) the place in it; `looks` says who looks for a place to throw at now."""
    now, count = obs.time, obs.alive.shape[0]
    live = obs.alive & obs.active

    def apart(a: Any, b: Any) -> Any:
        return jnp.linalg.norm(a[:, None] - b[None, :], axis=-1)

    draws = jax.random.uniform(jax.random.fold_in(key, 4), (6, count))
    radius, lasts = jnp.repeat(jnp.asarray([part[1:] for part in NAMED], jnp.float32), count, axis=0).T
    points = obs.counterattack & live.any() & (now >= state.point_at - _SLACK)
    smoked, burned, deaths = _killers_places(obs, facts, state)
    at_point = [
        _pick(places, stage, draw) for places, draw in zip((tables.around, tables.zone_areas), draws[:2], strict=True)
    ]
    new = jnp.concatenate([lost, smoked, burned, *(jnp.where(points, at, -1) for at in at_point)])
    killers = obs.positions[jnp.maximum(-1 if facts.killed_by is None else facts.killed_by, 0)]
    killers = jnp.broadcast_to(killers, (count, 3))
    spots = [_somewhere_in(tables, at, two) for at, two in zip(at_point, (draws[2:4], draws[4:]), strict=True)]
    # A place that overlaps one that is still named is not named. A point is named again as its time ends, so a name
    # does not stand in the way in its last moment.
    wide, middle = radius[:, None] + radius[None, :], jnp.concatenate([lost_at, killers, killers, *spots])
    stands = (state.named >= 0) & (now < state.named_until - _SLACK)
    asks = (new >= 0) & ~(stands[None, :] & (apart(middle, state.named_at) < wide)).any(axis=1)
    # Of those of one moment the first in the list goes before the others.
    near = apart(middle, middle) < wide
    adds = jnp.zeros(asks.shape, jnp.bool_)
    for _ in range(NAMED_PASSES):
        firsts = asks & ~(jnp.tril(near, -1) & asks[None, :]).any(axis=1)
        adds |= firsts
        asks &= ~(near & firsts[None, :]).any(axis=1)
    named = jnp.where(adds, new, state.named)
    named_at = jnp.where(adds[:, None], middle, state.named_at).astype(jnp.float32)
    until = jnp.where(adds, now + lasts, state.named_until)
    thrown = state.thrown & ~adds

    held = jnp.zeros((count, INCENDIARY + 1), jnp.bool_).at[:, : obs.explosives.shape[1]].set(obs.explosives > 0)
    # What each bot would throw at each place: the first kind of the list that it holds.
    kinds = jnp.stack(
        [
            jnp.where(
                held[:, jnp.asarray(of)].any(axis=1), jnp.asarray(of)[held[:, jnp.asarray(of)].argmax(axis=1)], -1
            )
            for of, *_ in NAMED
        ],
        axis=1,
    )[:, jnp.repeat(jnp.arange(len(NAMED)), count)]
    away = apart(obs.positions[obs.players], named_at)
    clear = (~live[:, None] | (away >= radius + MATE_MARGIN)).all(axis=0)
    fits = (named >= 0) & (now <= until) & ~thrown & clear & (kinds >= 0) & (away <= THROW_RANGE + radius)
    tries, at = jnp.full(count, -1, jnp.int32), jnp.full((count, 4), jnp.nan, jnp.float32)
    if facts.walls is None:
        fits &= _bit(tables.throws, _row(tables, obs.nav_area)[:, None], _row(tables, named)[None, :])
    ages = jnp.where(fits, until - lasts, jnp.inf)
    # Each bot takes the oldest place, and of the bots that take the same one the first throws.
    if facts.walls is None:
        which = ages.argmin(axis=1)
        throws = looks & fits.any(axis=1)
        throws &= ~jnp.tril(throws[None, :] & (which[:, None] == which[None, :]), -1).any(axis=1)
    else:
        throws, which, at, tries = _reachable(obs, facts, state, looks, fits, ages, named_at, radius)
    kind = jnp.where(throws, kinds[jnp.arange(count), which], -1).astype(jnp.int32)
    area = jnp.where(throws, named[which], -1).astype(jnp.int32)
    return (
        kind,
        area,
        at,
        _Throws(
            named,
            named_at,
            until,
            thrown.at[jnp.where(throws, which, named.shape[0])].set(True, mode="drop"),
            jnp.where(points, now + POINT_FOR, state.point_at),
            *deaths,
            state.think_at,
            tries,
            jnp.where(throws, now, jnp.where(live, state.throw_at, -jnp.inf)),
            jnp.where(
                throws,
                now + jnp.asarray(_throw_seconds(), jnp.float32)[jnp.maximum(kind, 0)],
                jnp.where(live, state.throw_until, -jnp.inf),
            ),
        ),
    )


def _stand_flashed(
    obs: TeamObservations, facts: StockFacts, state: StockState, orders: TeamOrders, new: StockState
) -> tuple[TeamOrders, StockState]:
    """The orders and the state with the bots that a flash stops: the game suspends all that they do. Such a bot goes on
    with the walk under way or stands, in the stance it has. It does not aim, turn, fire, reload or throw, and begins no
    callout. It goes on seeing and hearing, keeps its task, and aims anew afterwards, with the wait before the first
    shot."""
    if facts.flashed is None:
        return orders, new
    off = facts.flashed & obs.alive & obs.active

    def held(value: Any, other: Any) -> Any:
        return None if value is None else jnp.where(off, other, value).astype(value.dtype)

    listed = {name: jnp.where(off[:, None], getattr(state, name), getattr(new, name)) for name in _Places._fields}

    # Nothing asks for a walk meanwhile, and the one under way goes on to its end.
    count = obs.alive.shape[0]
    walk = _walk(
        state,
        obs.nav_area,
        obs.positions[obs.players],
        asks=jnp.full(count, -1, jnp.int32),
        rank=state.walk_rank,
        leg=state.walk_leg,
        fight=_Fight(*(getattr(state, name) for name in _Fight._fields)),
        ends=jnp.zeros(count, jnp.bool_),
    )
    walked = {name: held(getattr(new, name), value) for name, value in walk._asdict().items()}
    orders = orders._replace(
        move_area=held(
            orders.move_area,
            jnp.where(walk.walk_to >= 0, walk.walk_to, obs.nav_area if facts.halt is None else facts.halt),
        ),
        stance=held(orders.stance, facts.agent_stance[obs.players]),
        aim_agent=held(orders.aim_agent, -1),
        fire=held(orders.fire, False),
        reload=held(orders.reload, False),
        throw_kind=held(orders.throw_kind, -1),
        throw_area=held(orders.throw_area, -1),
        look=None if orders.look is None else jnp.where(off[:, None], 0.0, orders.look),
        suppress_at=None if orders.suppress_at is None else jnp.where(off[:, None], jnp.nan, orders.suppress_at),
    )
    task = ("mode", "in_combat", "area", "stage", "leave_at", "called", "counter_since", "look_after")
    new = new._replace(
        **{name: held(getattr(new, name), getattr(state, name)) for name in task},
        **listed,
        **walked,
        fight_from=jnp.where(off[:, None], state.fight_from, new.fight_from),
        fight_leg=held(new.fight_leg, state.fight_leg),
        target=held(new.target, -1),
        aware=held(new.aware, False),
        burst_end=held(new.burst_end, -jnp.inf),
        fired_at=held(new.fired_at, state.fired_at),
    )
    return orders, new


class _Posture(NamedTuple):
    """The posture each bot keeps (the `StockState` fields of the same names)."""

    sprints: Any
    low: Any
    low_until: Any
    silhouette_at: Any


def _scan(obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings) -> tuple[Any, Any]:
    """The silhouette of each agent for each bot (P x A), and when the next scan is. An agent without a clear line is
    `UNREAD`: one that the bot does not see and whose nav area its own does not see."""
    now, passed = obs.time, obs.time - state.time
    moved = jnp.linalg.norm((obs.positions - state.positions)[:, :2], axis=1)
    moves = moved > silhouettes.MOVES_OVER * jnp.where(passed > 0, passed, jnp.inf)
    light = facts.agent_light if facts.agent_shade is None else facts.agent_shade
    sorting = silhouettes.SETTINGS._replace(
        low=settings.light_low, medium=settings.light_medium, close=settings.dark_near
    )
    kind = silhouettes.kinds(light[obs.players], light, jnp.sqrt(obs.squared_distance), moves, sorting)
    kind = jnp.where(obs.enemies | facts.agent_open, kind, silhouettes.UNREAD).astype(jnp.int8)
    due = now >= state.scan_at - _SLACK
    return (
        jnp.where(due[:, None], kind, state.silhouettes),
        jnp.where(due, now + silhouettes.SETTINGS.every, state.scan_at),
    )


def _dark_silhouette(
    obs: TeamObservations, facts: StockFacts, state: StockState, settings: StockSettings, who: Any
) -> Any:
    """Whether the agent `who` (P) is a dark silhouette near each bot."""
    passed = obs.time - state.time
    speed = jnp.linalg.norm((obs.positions - state.positions)[:, :2], axis=1) / jnp.where(passed > 0, passed, jnp.inf)
    light = facts.agent_light
    return (
        (light[obs.players] > settings.light_medium)
        & (light[who] < settings.light_low)
        & (speed[who] <= STILL_SPEED)
        & (jnp.sqrt(obs.squared_distance[jnp.arange(who.shape[0]), who]) < settings.dark_near)
    )


def _postures(  # noqa: PLR0917 - the pieces of one call
    tables: StockTables,
    obs: TeamObservations,
    facts: StockFacts,
    state: StockState,
    mode: Any,
    area: Any,
    key: jax.Array,
    *,
    target: Any,
    settled: Any,
    recognise: Any,
    settings: StockSettings,
) -> _Posture:
    """The posture of each bot on its way to `area` (P, -1 for none). An attack on the `target` it recognised (P, -1 for
    none), a reload and the crouch at a hiding spot (`settled`) end a sprint and a low posture. `recognise`: the seconds
    until a bot recognises an enemy."""
    now, aware = obs.time, target >= 0
    reloads = jnp.zeros_like(settled) if obs.reloading is None else obs.reloading
    stops = aware | settled | reloads
    goal, at = _row(tables, area), obs.positions[obs.players]
    far = jnp.linalg.norm(tables.centers[goal] - at, axis=1) > HURRY_OVER
    same = (area == state.area) & (mode == state.mode)
    if facts.path_left is not None:
        # The path is that of the last decision's goal.
        known = (mode == LOOK) & same & ~jnp.isnan(facts.path_left)
        looks = (facts.path_left > HURRY_PATH) | (far & (facts.path_left >= CALM_PATH))
        far = jnp.where(known, looks, far)
    here = _row(tables, obs.nav_area)
    asks = (area >= 0) & (far | ((mode == RETAKE) & ~_bit(tables.sees, here, goal)))
    requested = (area >= 0) & ((mode == LOOK) | (mode == RETAKE) | (mode == COMBAT))
    # Each bot's own phase of the timer: the golden ratio spreads them.
    last, slot = (jnp.floor(t / RUN_AGAIN + obs.players * 0.618034) for t in (state.time, now))
    ends = requested & (~same | (slot > last))
    if facts.leaps is not None:
        # The path follower sets the run posture on the way to a ledge or a gap (`CINSPathFollower::Update`).
        ends |= (area >= 0) & facts.leaps
    # The low posture of an excited bot on its way to a place to investigate.
    level = jnp.floor(state.arousal)
    excited = level > LOW_OVER
    if obs.suppression is not None:
        excited |= obs.suppression > SUPPRESSED
    excited &= (mode == LOOK) & same & (slot > last)
    if facts.leaps is not None:
        excited &= ~facts.leaps
    low = jnp.where(ends, 0, state.low)
    low = jnp.where(excited, jnp.where(level < PRONE_FROM, _CROUCH, _PRONE), low)
    low = jnp.where(asks | stops, 0, low)
    # The posture for a dark silhouette, at the first sight of it. The attack begins later and cannot replace it.
    due = aware & (now >= state.silhouette_at - _SLACK)
    stands = facts.agent_stance[obs.players] == 0
    since = state.known_since[jnp.arange(target.shape[0]), jnp.maximum(state.target, 0)]
    fought = (state.target >= 0) & (state.time - since >= recognise - _SLACK)
    dark = (
        due & ~fought & stands & ~state.sprints & _dark_silhouette(obs, facts, state, settings, jnp.maximum(target, 0))
    )
    prone = idle_draw(obs.players, server_clock(facts.round_key) + now, 1.0) > DARK_PRONE_OVER
    draw = jax.random.uniform(jax.random.fold_in(key, 3), dark.shape)
    seconds = jnp.where(prone, _between(DARK_PRONE, draw), _between(DARK_CROUCH, draw))
    held = (now < state.low_until - _SLACK) & ~reloads
    until = jnp.where(dark & ~held & ~reloads, now + seconds, jnp.where(held, state.low_until, -jnp.inf))
    low = jnp.where(held, state.low, jnp.where(dark & ~reloads, jnp.where(prone, _PRONE, _CROUCH), low))
    return _Posture(
        (asks | (state.sprints & ~ends)) & ~stops & jnp.isneginf(until),
        low.astype(jnp.int8),
        until,
        jnp.where(due, now + SILHOUETTE_EVERY, state.silhouette_at),
    )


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
