"""Tables, constants, settings schemas, and state types for the stock-defender policy."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.model.nav import HidingSpotFlag
from mapgen.sim import (
    botpath,
    bullet_damage,
    fireperception,
    level0recoil,
    mapkeys,
    server_settings,
    sightfield,
)
from mapgen.sim.explosive_use import FIRE, FLASH, FRAG, INCENDIARY, SMOKE
from mapgen.sim.hullfield import GRAVITY
from mapgen.sim.jaxbatch import STAND_EYE_HEIGHT
from mapgen.sim.jaxmotor import (
    PRONE_EYE_HEIGHT,
    SIGHTED_CROUCH_EYE_HEIGHT,
)
from mapgen.sim.limits import KNOWN_SECONDS
from mapgen.sim.map import SimArea, SimMap, SimZone
from mapgen.sim.mapshare import filled_up
from mapgen.sim.policy import (
    STANCES,
)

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


def _row(tables: StockTables, area: Any) -> Any:
    """The row of each area id in the tables."""
    return jnp.clip(jnp.searchsorted(tables.ids, area, method="scan_unrolled"), 0, tables.ids.shape[0] - 1)


def _bit(packed: Any, row: Any, column: Any) -> Any:
    """Whether the packed matrix has the bit of each row and column."""
    return (packed[row, column >> 3] & (0x80 >> (column & 7)).astype(jnp.uint8)) != 0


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
