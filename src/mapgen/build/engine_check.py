"""The round-server runs of one engine check, and how their logs become the check's results.

An engine check (``docs/dev/engine-check.md``) plays ``fixture_measure`` with the measurement puppet and
compares the results with ``tests/fixtures/engine_golden.json``. One round server doing every
measurement takes too long, so the check splits the work into runs on up to ``LANES`` round servers that
play at the same time (a lane plays its runs one after the other):

- ``measure-1`` and ``measure-2``: the measurement steps (``mapgen_puppet_measure_steps``): the reloads,
  the slide and the rack of each weapon. The weapons and the jump, mantle, kit rack, door, door shot and
  breakable tries are split between the measurement runs, longest first, so the lanes carry about the same
  planned time (``STEP_COST_SECONDS``).
- ``aim-burst``: only when the check asks for it (``burst``). The burst test (``mapgen_puppet_measure_burst``):
  each weapon holds fire for 10 rounds at each wall of the aim-distance test, in many tries.
  Its log goes to ``aim_burst.json`` (``mapgen.build.aim_burst``).
- ``view-kick``: with ``aim-burst``. Bursts that do not steer after their first round
  (``mapgen_puppet_measure_burst_free``), with the fixed weapons of ``VIEW_KICK_WEAPONS``. Its log goes to
  ``view_kick.json`` (``mapgen.build.view_kick``).
- ``aim`` then ``aim-range``: the aim test (``mapgen_puppet_measure_wall``: ``AIM_ROUNDS`` standing
  rounds at each of the views of ``AIM_VIEWS``) and the aim-distance test.
- ``fire-control`` then ``pickup``: the fire-control test, which needs two puppets.
- ``grenade``: the grenade steps of each throwable of ``THROWABLES``: the throws, the cancels and the
  drop on death. A death try needs a teammate next to the body, so the run starts two puppets.
- ``pickup``: the pickup and drop steps (``PICKUP_STEPS``)
  of ``PICKUP_ITEMS``. A teammate puppet dies with each item, so the run also starts two puppets. Then the
  flash step: one ``FLASHBANG`` set off at the fixture's flashbang point for each flash station and view
  angle, which logs the flash the game set on the puppet. It rides in this run and not in ``grenade``, because
  that lane would become the longest of the check.
  Then the grenade_bounce step: each of ``BOUNCE_THROWABLES`` thrown onto each floor pad of the fixture
  and against its wall, and by a thrower who moves across the throw, with the grenade's position logged on
  every tick (``mapgen_puppet bounce`` lines).
- ``damage-1``, ``damage-2``, ...: only when the check asks for the damage lane (``DamageWork``). The
  weapon=ammo pairs go, longest first, into the fewest runs of at most ``DAMAGE_PAIRS_PER_RUN`` pairs whose
  planned time stays within ``DAMAGE_RUN_SECONDS``, each run on the lane with the least planned time so far;
  ``theater_compare.json`` then holds the comparison with the theater. With ``walls`` these runs fire at the
  fixture's wall stations and at a prone target seen from its side instead, and ``measure.json`` holds
  ``damage_walls`` and ``damage_sides``.
- ``magazine``: only when the check asks for it (``MagazineSequence``). One weapon plays a pattern of shots
  and reloads, once with no upgrade and once with each named upgrade; the run goes on the lane with the least
  planned time.
- ``sprint-throw-1``, ``sprint-throw-2``, ... and ``underbarrel``: only when the check asks for them
  (``ReloadPressWork``). A sprint-throw run plays the ``sprint_release_throw`` step of one throwable: the
  step of a fire grenade takes minutes, so several in one run could outlast the worker's limit of a run. The
  underbarrel run plays the ``underbarrel_reload`` step of every named rifle. Each goes on the lane with the
  least planned time, after every other run.
- ``ammo``: only when the check asks for it (``ammo_run``). The ammunition steps (``AMMO_STEPS``) with the fixed
  weapons and vest of ``AMMO_DRY``, ``AMMO_HOLD``, ``AMMO_SPARES``, ``AMMO_VEST`` and ``AMMO_PICKUPS``: the rounds of a
  full gun and its reload when clip and chamber are empty, a round-by-round load with the trigger held, the
  reserve a kit gives a shotgun, and the magazines a picked-up gun loads. The items of the pickup step come from
  a teammate puppet that dies, so the run starts two. It goes last, on the lane with the least planned time.
- ``hit-slow``, ``spawn-protection`` and ``bot-damage``: only when the check asks for their steps
  (``CombatRuleWork``), one run for each step. In the first, a Security puppet hits an Insurgent puppet that
  runs, sprints or crouches, once in each hit group, and the plugin logs the runner's speed at every command.
  In the second, an Insurgent puppet shoots a Security puppet in and out of its spawn zone at set times after
  its spawn; a second Security puppet keeps the round alive. In the third, a stock Insurgent bot shoots the
  one Security player at each value of ``bot_damage``; it needs the fixture's nav mesh. Each goes on the lane
  with the least planned time, after every other run.
- ``stock-fire``: only when the check asks for it (``stock_fire_run``). One stock Insurgent bot, with the bot
  settings of the owner's servers (``mapgen.build.bot_settings``), and one still puppet: how the bot aims and
  fires after it first sees the puppet, at each range in a dark and a bright room. It goes after the
  other runs that a check can ask for, except ``movement``, on the lane with the least planned time.
- ``movement``: only when the check asks for it (``movement_run``). The movement step with ``MOVEMENT_WEAPONS``:
  how the speed follows the inputs with the sights up, in a reload, at a stop, a reversal and the end of a
  sprint, while going prone, while firing in a crawl and after a hit. The runner of the hit case is a teammate
  puppet, so the run starts two. It goes last, on the lane with the least planned time.
- ``bot-fire``: only when the check asks for it (``bot_fire_run``). One stock Insurgent bot with
  ``BOT_FIRE_WEAPON``, the bot settings of our servers and the difficulty ``BOT_FIRE_DIFFICULTY`` fires at a
  puppet in the open, from three distances, while the plugin holds the bot's suppression at three levels. It goes
  after the movement run, on the lane with the least planned time.
- ``round-rules``: the only run of a check that asks for it (``round_rules_run``). Its upload holds the two-point map
  ``fixture_checkpoint`` under the name ``MAP_NAME``, which has no station of the other runs. Puppets of both teams
  play the capture, respawn and counterattack cases of ``mapgen.build.round_rules``. Its results go to
  ``ROUND_RULES_FILE``.
- ``counterattack``: beside ``round-rules``, on a round server of its own (``counterattack_run``). The same plugin
  and map take an objective many times with a set number of attackers alive, and the game's own draw says whether a
  counterattack starts. Its counts go to ``COUNTERATTACK_FILE`` (``mapgen.build.counterattack``).
- ``ladder``: the ladder, crouch, lean and hit-group steps (``LADDER_STEPS``), with the kit of
  ``aim_range_weapon``.
- ``light``: one stock Insurgent bot (``LIGHT_BOTS``) and one puppet. In each lit room of the fixture, the
  plugin moves the bot to the room's bot station, facing the puppet, and logs the seconds to its first
  shot. The run needs the fixture's nav mesh and follows ``grenade`` on its lane. The further light runs of a
  check with many ``light_rounds`` go on the lane with the least planned time, before the damage and magazine runs.
- ``suppression``: two puppets. The measuring puppet fires one weapon (``SUPPRESSION_WEAPON``) past the
  other, which the plugin makes an enemy for the try, at each miss distance and through a wall, and logs the
  rise of the target's suppression level and its fall; then it fires at the aim wall with its own level
  held at 0, 50 and 100 and logs the spread. The run follows ``pickup`` on its lane.
- ``cache-attacker``: only when the check asks for it (``cache``). The cache step: each try makes a new
  weapon cache in the fixture's flashbang lane and damages it once with one source of ``CACHE_BLAST`` or
  ``CACHE_FIRE``, from the run's one puppet, on Security. Only the defending side has caches, and only
  the attackers' explosives and fire damage them (bullets do none), so the check has no defender's and no
  bullet tries. The run goes on the lane with the least planned time, after the light runs.

The aim-distance test (``mapgen_puppet_measure_aim_range``) checks the brain's aim rule in the engine.
The check draws ``AIM_RANGE_SHOTS`` aim offsets for each wall distance of ``AIM_RANGE_DISTANCES`` with
the brain's own seeded ``AimErrors`` (``mapgen.sim.limits.aim_spread_at``), and the run hands them to
the plugin in the file ``AIM_RANGE_FILE``; the plugin turns the view by each offset and fires one shot
of ``aim_range_weapon``. The rule is not ported to the plugin, so a change of the brain's rule shows in
the engine. ``aim_range.json`` is the reader's document (``mapgen.build.aim_range``) with, for each
axis of a group, the ``aim_std`` of the rule's offsets; ``mapgen.build.aim_range_check`` judges it.

Every run plays at ``host_timescale`` ``TIMESCALE``. The plugin measures in game time, so what the
engine computes in every tick does not change with it. What the game's own bots decide does: the game
marks the bots that may think once per host frame (static read of ``NextBotManager::Update``), and at
this timescale a frame holds several ticks. In 12 runs the bots thought every 6 to 10 ticks (6 ticks:
3 %, 10 ticks: 45 %), where a server in real time lets them think every 6. A comparison with the
simulator's bots has to allow for that. Each run first turns the game log on
(``START_COMMANDS``): the plugin writes its measurement lines only to the game log, and
``sv_logecho`` copies them to the console the run reads.

A run times out when no step ends for ``STEP_SECONDS``: a run's length grows with its steps, while one
step's does not. The timeout names the last step that ended and the plugin's last line.

The compiled map is cached under ``bsp_cache_key``: a new compile happens only when the VMF or the
compile image changes.

``measure.json`` comes from the lines of every run, read in plan order. ``aim.json`` comes from the aim
run only, ``aim_range.json`` from the aim-range run only: the other runs fire too, but not at fixed
views, so their bullets say nothing about the aim.
The same logs give the same bytes.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from mapgen.build.aim import read_aim
from mapgen.build.aim_burst import read_aim_burst
from mapgen.build.aim_range import read_aim_range
from mapgen.build.bot_settings import BOT_SETTINGS_FILE, settings_text
from mapgen.build.measure import WEAPON_CLASSES, read_measurements
from mapgen.build.measure_ammo import STEPS as AMMO_STEPS
from mapgen.build.measure_bot_fire import STEP as BOT_FIRE_STEP
from mapgen.build.measure_movement import STEP as MOVEMENT_STEP
from mapgen.build.measure_stock_fire import STEP as STOCK_FIRE_STEP
from mapgen.build.playtest import MEASURE_FIXTURE, timescale_commands
from mapgen.build.puppet_level0 import AimErrors
from mapgen.build.theater import Node, Theater, records, resolve_imports

MAP_NAME = MEASURE_FIXTURE
MEASURE_FILE = "measure.json"
AIM_FILE = "aim.json"
AIM_RANGE_FILE = "aim_range.json"
AIM_BURST_FILE = "aim_burst.json"
VIEW_KICK_FILE = "view_kick.json"
ROUND_RULES_FILE = "round_rules.json"
COUNTERATTACK_FILE = "counterattack.json"
THEATER_COMPARE_FILE = "theater_compare.json"
# The offsets file of the aim-range run, under the game folder of its round server.
AIM_RANGE_OFFSETS = "addons/sourcemod/data/mapgen_aim_range.txt"
# The walls of fixture_measure's aim-distance station, in units from the eye.
AIM_RANGE_DISTANCES = (250, 500, 1000, 2000, 3000)
# Shots per wall. At 60 the gate's bound on a standard deviation (``mapgen.build.aim_range_check``: 95%
# for the whole check, split over its 20 comparisons) is about -26% to +29% of it, so an aim error of
# one angle at every distance fails where the rule's spread is under about two thirds of it (from
# 1,000 units for the default 1.5 degrees), and the run stays short: 300 shots with a pause for the
# recoil take about a minute at TIMESCALE.
AIM_RANGE_SHOTS = 60
# The seed of the drawn offsets: the same plan gives the same offsets, so a check can be repeated.
AIM_RANGE_SEED = 1041
TIMESCALE = 4
# The measurement lanes share the weapons; the aim, grenade and pickup lanes are fixed work.
MEASURE_LANES = 2
LANES = MEASURE_LANES + 3
# The plugin's limit on mapgen_puppet_measure_weapons.
MAX_WEAPONS = 8
# The views of the aim test, ``PITCH YAW`` in degrees: the four yaws, level and 20 degrees up.
AIM_VIEWS = tuple(f"{pitch} {yaw}" for pitch in (0, -20) for yaw in (0, 90, 180, 270))
AIM_ROUNDS = 5
AIM_STANCES = "stand"
# The fire-control test needs a shooter and its teammate; the target is a point on a wall.
FIRE_CONTROL_PUPPETS = 2
MEASURE_PUPPETS = 1
RELOAD_STEPS = ("reload_tactical", "reload_empty", "reload_interrupt")
# The steps each measurement run does for each of its weapons: the reloads, the slide, the rack, then the
# stance changes.
WEAPON_STEPS = (*RELOAD_STEPS, "slide", "rack", "stance")
# The steps a check does once, in one of the measurement runs. rack_kit times the puppet's own kit; door
# tries each door of the map with each input; door_shot fires at a target behind each closed door with the
# run's first weapon; breakable breaks each breakable with that weapon and with blast damage.
BODY_STEPS = ("jump", "mantle", "rack_kit", "door", "door_shot", "breakable")
AIM_RUN = "aim"
AIM_RANGE_RUN = "aim-range"
AIM_BURST_RUN = "aim-burst"
# The free bursts: three guns that fire every 6, 5 and 7 ticks, at the one wall the puppet aims at before round 1.
VIEW_KICK_RUN = "view-kick"
VIEW_KICK_WEAPONS = ("weapon_m249", "weapon_m4a1", "weapon_ump45")
VIEW_KICK_DISTANCE = 1000
FIRE_CONTROL_RUN = "fire-control"
GRENADE_RUN = "grenade"
# The throwables of the stock kits that a player throws by hand, as the theater lists them
# (``docs/design/game-mechanics.md``, Throwables), and those of them that start a fire.
THROWABLES = ("weapon_anm14", "weapon_f1", "weapon_m18", "weapon_m67", "weapon_m84", "weapon_molotov")
FIRE_THROWABLES = ("weapon_anm14", "weapon_molotov")
GRENADE_STEPS = ("grenade", "grenade_cancel", "grenade_death")
# How the theater names the ``weapon_class`` of a grenade, and the key of an explosive that leaves a burning area.
GRENADE_CLASS_PREFIX = "grenade_"
BURNING_KEY = "AreaDamageTime"
# The explosive the flash step sets off: the theater's name of the M84 stun grenade.
FLASHBANG = "grenade_m84"
# The death tries need a teammate puppet next to the body.
GRENADE_PUPPETS = 2
PICKUP_RUN = "pickup"
PICKUP_STEPS = ("pickup", "pickup_load", "drop_life", "drop_limit", "flash", "grenade_bounce")
# The throwables the grenade_bounce step throws onto each floor pad and against the wall: a frag, a smoke
# and a fire grenade, which differ in mass and in what they do when they stop.
BOUNCE_THROWABLES = ("weapon_m67", "weapon_m18", "weapon_molotov")
# The items a teammate drops on death for the puppet to pick up (a firearm of the held weapon's slot, one
# of the same class and a throwable), the weapon the puppet holds, and the firearms whose magazines a load
# try carries into the held weapon: the same firearm, another with the same ammo, and one with other ammo.
PICKUP_ITEMS = ("weapon_m4a1", "weapon_m67", "weapon_ump45")
PICKUP_HELD = "weapon_m4a1"
# The items whose life on the ground a drop_life try watches, a firearm and a throwable: each watch is long.
PICKUP_LIFE = ("weapon_m4a1", "weapon_m67")
PICKUP_CARRIED = ("weapon_m249", "weapon_m4a1", "weapon_ump45")
# The pickup tries need a teammate puppet to die with the item.
PICKUP_PUPPETS = 2
# The climbs, the exits and the crouches at the ladder and the low gaps, and the leans and the hit-group
# scans in each stance; they need no weapon of their own.
LADDER_RUN = "ladder"
# The light run: a stock Insurgent bot's time to its first shot at the puppet in each lit room of the
# fixture. Only this run and the bot-damage, stock-fire and bot-fire runs have a bot, so its shots disturb no
# other measurement.
LIGHT_RUN = "light"
LIGHT_STEPS = ("light",)
LIGHT_BOTS = 1
# The cache run: the damage a weapon cache takes from each source of a Security puppet. The blast and fire
# sources pair the weapon a player uses with the explosive entity that the theater's explosives block names
# for it.
CACHE_STEPS = ("cache",)
CACHE_ATTACKER_RUN = "cache-attacker"
CACHE_BLAST = ("weapon_m67=grenade_m67", "weapon_rpg7=rocket_rpg7")
CACHE_FIRE = ("weapon_molotov=grenade_molotov", "weapon_anm14=grenade_anm14")
# The suppression run: one puppet fires past a second one, which the plugin makes its enemy for each try.
SUPPRESSION_RUN = "suppression"
SUPPRESSION_STEPS = ("suppression",)
SUPPRESSION_WEAPON = "weapon_m4a1"
SUPPRESSION_PUPPETS = 2
# The rounds of light tries the plugin plays without ``mapgen_puppet_measure_light_rounds`` (what
# ``LIGHT_SECONDS`` plans for, and what the gate runs), and the most it plays.
LIGHT_DEFAULT_ROUNDS = 3
MAX_LIGHT_ROUNDS = 30
# The most rounds one light run plays: 10 rounds are 60 tries of at most 22 game seconds, 330 wall seconds
# at TIMESCALE, inside the worker's 600 s limit of a run and the plugin's measurement round of 3600 game
# seconds. More rounds are split into runs named ``light``, ``light-2``, ...
LIGHT_ROUNDS_PER_RUN = 10
MAX_LIGHT_RUNS = -(-MAX_LIGHT_ROUNDS // LIGHT_ROUNDS_PER_RUN)
# The damage lane: the plugin takes at most 8 weapon=ammo pairs and 8 armour items in a run.
DAMAGE_RUN = "damage"
DAMAGE_PAIRS_PER_RUN = 8
MAX_DAMAGE_ARMOUR = 8
MAX_DAMAGE_PAIRS = 32
# The distances a request may name: the plugin takes at most 4, along the 3000 units of the damage lane,
# and at most 50 shots a try. Without them the tries shoot from DEFAULT_DAMAGE_DISTANCES.
MAX_DAMAGE_DISTANCES = 4
MAX_DAMAGE_DISTANCE = 3000
MAX_DAMAGE_SHOTS = 50
# The shots of each wall try when the request names none: enough for a median that a stray does not move.
WALL_SHOTS = 10
DEFAULT_DAMAGE_DISTANCES = 2
MAX_DAMAGE_RUNS = 8
# The planned wall seconds a damage run may hold, its start included: half the worker's 600 s limit of a
# run, because a weapon whose bullets stray from the aimed hit group fires every shot of each group.
DAMAGE_RUN_SECONDS = 300
LADDER_STEPS = ("ladder", "ladder_exit", "crouch", "crouch_gap", "lean", "hitgroup")
# The magazine run: one weapon fires and reloads by a fixed pattern, once with no upgrade and once with each
# named upgrade, and the plugin logs every carried magazine after each reload (``MagazineSequence``).
MAGAZINE_RUN = "magazine"
MAGAZINE_STEP = "magazine_sequence"
# The plugin's limits: upgrades in one run, entries of a pattern and rounds of one fire entry.
MAX_SEQUENCE_UPGRADES = 7
MAX_PATTERN = 16
MAX_PATTERN_ROUNDS = 200
# The pattern the engine check of partial magazines asks for: a tactical reload after 5 rounds, then
# another after 10 more.
DEFAULT_PATTERN = ("fire 5", "reload", "fire 10", "reload")
# The steps a check can add with ``ReloadPressWork``: a throw pressed after a sprint, and the reload of an
# underbarrel launcher; the runs they play in, and the most throwables a check names. The plugin does the
# underbarrel step for the rifles of its UNDERBARREL_HOSTS only and skips another weapon without a word, so a
# check refuses one.
SPRINT_THROW_STEP = "sprint_release_throw"
UNDERBARREL_STEP = "underbarrel_reload"
RELOAD_PRESS_STEPS = (SPRINT_THROW_STEP, UNDERBARREL_STEP)
SPRINT_THROW_RUN = "sprint-throw"
UNDERBARREL_RUN = "underbarrel"
MAX_SPRINT_THROWABLES = 8
# The ammunition run: the guns fired until dry and reloaded, those that load round by round, the shotguns whose
# kit reserve is read with the vest every simulated kit wears, and the picked-up guns with the gun whose magazines
# the puppet carries (another gun of the same ammo type, and one of another type).
AMMO_RUN = "ammo"
AMMO_DRY = ("weapon_uzi", "weapon_m16a1", "weapon_rpk", "weapon_mp5", "weapon_scar")
AMMO_HOLD = ("weapon_m590", "weapon_m40a1")
AMMO_SPARES = ("weapon_m590", "weapon_toz", "weapon_m1014")
AMMO_VEST = "sec_chest_rig"
AMMO_PICKUPS = (
    ("weapon_m4a1", "weapon_mk18"),
    ("weapon_mp5", "weapon_sterling"),
    ("weapon_m4a1", "weapon_m249"),
)
# The stock-fire run: how a stock Insurgent bot aims and fires after it sees the puppet.
STOCK_FIRE_RUN = "stock-fire"
# The movement run: the gun that plays every case, then a shotgun that weighs more, which plays only the stop.
MOVEMENT_RUN = "movement"
MOVEMENT_WEAPONS = ("weapon_m4a1", "weapon_m1014")
MOVEMENT_PUPPETS = 2
# The bot-fire run: the gun of the stock bot, a common Insurgent rifle, and its difficulty, the game's own
# default of ins_bot_difficulty (0 easy, 1 normal, 2 hard, 3 impossible).
BOT_FIRE_RUN = "bot-fire"
BOT_FIRE_WEAPON = "weapon_akm"
BOT_FIRE_DIFFICULTY = 1
# The settings of ``bot_settings`` that this run does not take from there: the difficulty is ``BOT_FIRE_DIFFICULTY``,
# and the damage stays at the game's own value, 1, as in training.
BOT_FIRE_LEFT_OUT = ("ins_bot_difficulty", "bot_damage")
BOT_FIRE_BOTS = 1
ROUND_RULES_RUN = "round-rules"
COUNTERATTACK_RUN = "counterattack"
# RR_ATTACKERS and RR_DEFENDERS of mapgen_round_rules.inc.
ROUND_RULES_PUPPETS = 6
ROUND_RULES_INSURGENTS = 2
UNDERBARREL_HOSTS = ("weapon_akm", "weapon_enfield", "weapon_m16a4", "weapon_m4a1")
# The steps a check can add with ``CombatRuleWork``, each in its own run: the slow-down of a hit runner, the
# protection after a spawn and the health that a stock bot's bullets take at each value of ``bot_damage``.
HIT_SLOW_STEP = "hit_slow"
SPAWN_PROTECTION_STEP = "spawn_protection"
BOT_DAMAGE_STEP = "bot_damage"
COMBAT_RULE_STEPS = (HIT_SLOW_STEP, SPAWN_PROTECTION_STEP, BOT_DAMAGE_STEP)
HIT_SLOW_RUN = "hit-slow"
SPAWN_PROTECTION_RUN = "spawn-protection"
BOT_DAMAGE_RUN = "bot-damage"
# The rifle that fires in both puppet steps, and the grenade that the plugin's spawn-protection case throws.
COMBAT_WEAPON = "weapon_m4a1"
COMBAT_GRENADE = "weapon_m67"
BOT_DAMAGE_VALUES = ("1", "0.25", "0")
BOT_DAMAGE_BOTS = 1
MEASURE_STEPS = (*RELOAD_PRESS_STEPS, *COMBAT_RULE_STEPS)
_PATTERN_FIRE = re.compile(r"fire ([1-9][0-9]{0,2})")
# Every run name a plan can hold; the build service serves only the files of these runs.
RUN_NAMES = (
    "measure-1",
    "measure-2",
    AIM_RUN,
    AIM_RANGE_RUN,
    AIM_BURST_RUN,
    VIEW_KICK_RUN,
    FIRE_CONTROL_RUN,
    GRENADE_RUN,
    PICKUP_RUN,
    LADDER_RUN,
    *(f"{DAMAGE_RUN}-{number}" for number in range(1, MAX_DAMAGE_RUNS + 1)),
    MAGAZINE_RUN,
    LIGHT_RUN,
    *(f"{LIGHT_RUN}-{number}" for number in range(2, MAX_LIGHT_RUNS + 1)),
    CACHE_ATTACKER_RUN,
    SUPPRESSION_RUN,
    *(f"{SPRINT_THROW_RUN}-{number}" for number in range(1, MAX_SPRINT_THROWABLES + 1)),
    UNDERBARREL_RUN,
    AMMO_RUN,
    HIT_SLOW_RUN,
    SPAWN_PROTECTION_RUN,
    BOT_DAMAGE_RUN,
    STOCK_FIRE_RUN,
    MOVEMENT_RUN,
    BOT_FIRE_RUN,
    ROUND_RULES_RUN,
)
# What the game answers when the plugin asks whether a puppet is a bot: 1, 0, or -1 when it cannot ask.
_BOT_FLAG = re.compile(r"mapgen_puppet bot_flag uid=(?P<uid>\d{1,9}) bot=(?P<bot>-1|0|1) ")
# The plugin's last line of every run, the fire-control test's included, whether it passed or failed.
MEASURE_END = "mapgen_puppet measure_done "
# The line the plugin writes when a step ends, whatever its status.
STEP_END = "mapgen_puppet measure step "
PLUGIN_LINE = "mapgen_puppet "
# The line of one damage measurement; a damage step of a bolt-action weapon runs longer than STEP_SECONDS.
DAMAGE_LINE = "mapgen_puppet measure damage "
# The line of one bullet, hit or miss: a try whose bullets all miss writes no damage line.
DAMAGE_SHOT_LINE = "mapgen_puppet measure damage_shot "
# The line of one bullet of a wall try, which writes neither of the two above.
DAMAGE_WALL_LINE = "mapgen_puppet measure damage_wall "
# The line of one bullet of a try at a prone target seen from its side.
DAMAGE_SIDE_LINE = "mapgen_puppet measure damage_side "
# The line of one light try; a light step of many rounds runs longer than STEP_SECONDS.
LIGHT_LINE = "mapgen_puppet measure light "
# The lines of the stock_fire step, which has 60 tries and runs longer than STEP_SECONDS.
STOCK_FIRE_LINE = f"mapgen_puppet measure {STOCK_FIRE_STEP}"
# The lines of the launcher step; a try watches its round for seconds and writes its shot line only at its end.
LAUNCHER_LINE = "mapgen_puppet measure launcher_"
# The line of one sprint_release_throw try; the step of a fire grenade waits for each fire to burn out, so it
# runs longer than STEP_SECONDS.
SPRINT_THROW_LINE = f"mapgen_puppet measure {SPRINT_THROW_STEP} "
# The lines that end one try, or one hit, of the combat rule steps: each of those steps is many tries of one
# weapon, so it runs longer than STEP_SECONDS.
COMBAT_LINES = tuple(f"mapgen_puppet measure {step} " for step in COMBAT_RULE_STEPS)
# The line of one bot-fire try: the step has 18 tries of more than a minute of game time each.
BOT_FIRE_LINE = f"mapgen_puppet measure {BOT_FIRE_STEP} "
ROUND_EVENT_LINE = "mapgen_puppet round_event "
# Wall seconds a run may go without a step ending; at ``TIMESCALE`` that is 480 game seconds.
STEP_SECONDS = 120.0
# The plugin writes its measurement lines only to the game log; ``sv_logecho`` copies them to the console.
LOG_COMMANDS = ("log on", "sv_logecho 1")
# What a run sends once the server is quiet, before the round starts and the puppets measure.
START_COMMANDS = (*LOG_COMMANDS, *timescale_commands(TIMESCALE))
# The most stock Insurgent bots one run can ask for.
MAX_BOTS = 8
# The file beside the fixture's nav mesh that records the SHA-256 of the VMF the nav was made from, in the
# ``sha256sum`` format (``<hash>  <name>``).
NAV_SOURCE_SUFFIX = ".vmf.sha256"
_RECORDED_HASH = re.compile(r"([0-9a-f]{64})(?:\s|$)")


# A game log line starts with ``L MM/DD/YYYY - HH:MM:SS: ``.
STAMP_PATTERN = re.compile(r"L \d\d/\d\d/\d{4} - (?P<h>\d\d):(?P<m>\d\d):(?P<s>\d\d): ")
# What one planned item costs in wall seconds at ``TIMESCALE``, used only to balance the lanes. They are
# fitted to the measured play time of the runs (a lane of three rifle, smg and lmg weapons, a lane of a
# sniper and a shotgun with the jump and mantle tries, the aim run and the fire-control run); the log
# prints each step's real game time so they can be refreshed. The rack steps are measured below: rack
# adds a shot to each pickup and resupply try and a buy and a resupply to each resupply try, and rack_kit
# adds a respawn and a second firearm, over the costs of the earlier rack tries. The resupply tries now
# resupply twice without the game's delay, and the kit holds the class's secondary as well.
RUN_START_SECONDS = 8
STEP_COST_SECONDS = {
    "reload_tactical": 13,
    "reload_empty": 17,
    "reload_interrupt": 15,
    "slide": 16,
    # Measured: per weapon, the mean of 5 weapons in a build-service engine check (lmg 56, sniper 72, smg
    # 40, rifle 48 and shotgun 56 game seconds) over the timescale.
    "rack": 14,
    # Measured: 24 game seconds in a build-service engine check over the timescale.
    "rack_kit": 6,
    # Measured: 12 game seconds (the same in two build-service engine checks) over the timescale.
    "jump": 3,
    # Measured: 356 game seconds in two build-service engine checks over the timescale.
    "mantle": 89,
    # Measured: 188 game seconds in two build-service engine checks over the timescale. 24 tries, each a
    # settle and up to a 6 game-second wait for a door that does not open or an open, a pass and a 3
    # game-second wait for one that does.
    "door": 47,
    # Measured: 24 game seconds in a build-service engine check over the timescale. 8 tries, each a give, a
    # settle at a closed door and 5 taps of the trigger.
    "door_shot": 6,
    # Measured: the blast step (12 game seconds) and the weapon step (8) of a build-service engine check
    # over the timescale. Each try is a respawn, a settle and a few shots or blast steps.
    "breakable": 5,
    # Measured: the game seconds of each step in a build-service run over the timescale (ladder 28,
    # ladder_exit 16, crouch 12, crouch_gap 100 for 24 gap tries).
    "ladder": 7,
    "ladder_exit": 4,
    "crouch": 3,
    "crouch_gap": 25,
    # Not yet measured: 9 tries, each a settle of 2 game seconds in its stance and a lean held 1.5.
    "lean": 10,
    # Not yet measured: 3 tries, each a settle of 2 game seconds in its stance, 1 more for the pose and
    # two commands of rays.
    "hitgroup": 3,
    # Measured: a damage step of the stock theater, 4 armour items and none at 2 distances, took at most
    # 236 game seconds at timescale 4 for a weapon that has a rounds_per_minute: 12 wall seconds for each
    # weapon and armour item. A weapon without one cycles by hand (a bolt action or a pump) and took up to
    # 668 game seconds: 34 wall seconds for each weapon and armour item.
    "damage": 12,
    "damage_manual": 34,
    # Not yet measured: one try is a give, a settle of 2 game seconds, the shots and two reloads.
    "magazine_sequence": 8,
    # Not yet measured: 5 tries, each a give, a settle of 2 game seconds, half a second standing and a
    # crouch and a stand of at most 3 game seconds each (about 1.5 when the eye settles at once).
    "stance": 6,
    # Measured: the longest sprint_release_throw step (50 tries) of a frag or a stun grenade, 456 game
    # seconds, and of a fire grenade, 1052, and the longest underbarrel_reload step of one rifle, 44, in
    # rounds of the builder image over the timescale.
    "sprint_release_throw": 114,
    "sprint_release_throw_fire": 263,
    "underbarrel_reload": 11,
    # Not yet measured. 39 tries, each a settle, a warm-up of 1.5 game seconds, the hit and a watch of 3, with
    # some shots that meet another hit group and play again: about 380 game seconds at TIMESCALE.
    "hit_slow": 95,
    # Not yet measured. 21 tries that end 10 game seconds after a spawn, 3 of them 31, and the waits for the
    # waves: about 336 game seconds at TIMESCALE.
    "spawn_protection": 84,
    # Not yet measured. 9 tries (3 rounds of 3 values) that end at 8 hits or after 30 game seconds: at most
    # about 290 game seconds at TIMESCALE.
    "bot_damage": 72,
}
# The reloads and the slide of a sniper or a shotgun take longer: they reload one round at a time.
CLASS_SCALE = {"sniper": 1.4, "shotgun": 1.4}
# The steps whose cost scales with the weapon class.
SCALED_STEPS = (*RELOAD_STEPS, "slide")
AIM_SECONDS = 131
# Measured: the aim-distance run took at most 81 s from the server start to its end in three build-service
# engine checks. A few seconds more, less ``RUN_START_SECONDS``.
AIM_RANGE_SECONDS = 76
# Not yet measured: the burst run, per weapon 100 tries (20 bursts at each of the 5 walls) of a settle of 2
# game seconds and a burst of at most 2, about 100 seconds at TIMESCALE.
AIM_BURST_SECONDS = 100
# Not yet measured: the view-kick run, per weapon 20 bursts of a settle of 2 game seconds, a burst of at most 2 and
# half a second of watching, over TIMESCALE.
VIEW_KICK_SECONDS = 23 * len(VIEW_KICK_WEAPONS)
# Measured: the fire-control run took at most 49 s in the same three checks. A few seconds more, less
# ``RUN_START_SECONDS``.
FIRE_CONTROL_SECONDS = 44
# Measured: the play of the grenade run on a build-service engine check.
GRENADE_SECONDS = 241
# Not yet measured: the flash step of the pickup run, 24 tries of a settle of 2 game seconds and the
# flashbang's fuse of 1.8 (the theater's FuseTime), about 94 game seconds at TIMESCALE.
FLASH_SECONDS = 24
# Not yet measured: the grenade_bounce step, 36 tries (3 throwables, 4 floor pads, the wall and the throw on
# the move, 2 tries each) of a settle of 2 game seconds, a throw and a watch of at most 10, about 290 game
# seconds at TIMESCALE.
BOUNCE_SECONDS = 72
# Not yet measured: the light run of LIGHT_DEFAULT_ROUNDS rounds, 18 tries (3 rooms, 2 bot stations) of a
# settle of 2 game seconds and a watch that ends at the bot's first shot, at most 20 (well above the stock
# bot_silhouette_readtime_dark of 7). A watch that runs to its end makes the run longer than planned.
LIGHT_SECONDS = 50
# Not yet measured: one cache run, 12 blast tries of a settle of 2 game seconds and a watch of 8 and 8 fire
# tries of a settle of 2 and a watch of 20, about 296 game seconds at TIMESCALE.
CACHE_SECONDS = 80
# Measured: the play of the suppression run on a build-service round server (21 rise tries, 3 of them with
# the decay watch, 3 spread tries of 10 bullets, and 3 sway tries of 1 game second of sights and a 6 second
# watch), 58 seconds.
SUPPRESSION_SECONDS = 58
# Measured: the play of the pickup steps alone on a build-service round server (15 pickups and 6 loads,
# 2 drop_life tries of a 120 game-second watch, one drop_limit try).
PICKUP_SECONDS = 188
# Not yet measured: 45 tries of 10 to 25 game seconds, about 800 game seconds at TIMESCALE.
AMMO_SECONDS = 200
# Not yet measured: 60 tries (2 rooms, 3 ranges, 10 tries each) of a settle of 2 game seconds, a wait for the first
# sight of about 3 (at most 20) and a watch of 10, about 900 game seconds at TIMESCALE. If every wait runs to its
# end, the run takes 480 wall seconds, inside the worker's limit of 600.
STOCK_FIRE_SECONDS = 230
# Not yet measured: 33 tries of 4 to 12 game seconds, about 210 game seconds at TIMESCALE.
MOVEMENT_SECONDS = 60
# Not yet measured: 18 tries (3 distances, 3 levels, 2 rounds) of a settle of 2 game seconds, a rest of 32 and a
# watch of 60, 1692 game seconds at TIMESCALE: inside the worker's 600 s limit of a run.
BOT_FIRE_SECONDS = 423
# Not yet measured: two rounds of ten cases of at most 695 game seconds in all, at TIMESCALE, and the waits between.
ROUND_RULES_SECONDS = 380
# Measured: a capture of the counterattack tries takes about 5 wall seconds, and the last point's two captures
# about 10. The 82 tries of the two-point map are about 470 seconds with the server's start.
COUNTERATTACK_SECONDS = 470


# A theater name is the stem of a file under scripts/theaters; it is also a server console argument.
THEATER_NAME = re.compile(r"[A-Za-z0-9_]{1,64}")


def check_theater_name(name: str) -> None:
    """Raise ``EngineCheckError`` unless ``name`` is a plain theater file stem."""
    if THEATER_NAME.fullmatch(name) is None:
        raise EngineCheckError(f"theater {name!r} must be 1 to 64 letters, digits or underscores")


class EngineCheckError(ValueError):
    """A weapon table the check cannot plan with."""


@dataclass(frozen=True)
class EngineRun:
    """One round server's play: its name, the puppets it starts and the plugin settings it sets."""

    name: str
    puppets: int
    convars: tuple[tuple[str, str], ...]
    # Files the run's round server needs, as (path under the game folder, text).
    files: tuple[tuple[str, str], ...] = ()
    # Stock Insurgent bots the run adds once the server takes commands; they need the fixture's nav mesh.
    bots: int = 0
    # Insurgent puppets, beside the ``puppets`` on Security.
    insurgents: int = 0
    # The run throws a grenade that leaves a fire, and waits for each fire to burn out.
    burns: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.bots <= MAX_BOTS:
            raise EngineCheckError(f"run {self.name} asks for {self.bots} bots; a run takes 0 to {MAX_BOTS}")

    def start_commands(self) -> list[str]:
        """What the run sends once the server is quiet: the log and timescale commands, then its bots."""
        return [*START_COMMANDS, *([f"ins_bot_add_t2 {self.bots}"] if self.bots else [])]

    def convar_lines(self) -> list[str]:
        """The plugin settings of the run, one server command each."""
        return [f'{key} "{value}"' for key, value in self.convars]

    def config_lines(self) -> list[str]:
        """The server commands of the run, ``host_timescale`` last."""
        return [*self.convar_lines(), f"host_timescale {TIMESCALE}"]

    def finished(self, line: str) -> bool:
        """Whether ``line`` is the plugin's last line of this run."""
        return MEASURE_END in line


@dataclass
class RunProgress:
    """How far a run got, read from its console: the last step that ended and the plugin's last line."""

    step: str | None = None
    last_line: str | None = None
    # Clock readings of the plugin's first line and of the last step line.
    first_at: float | None = None
    last_step_at: float | None = None

    def read(self, line: str, now: float = 0.0) -> bool:
        """Note ``line``, read at clock reading ``now``; whether it shows progress: a step ended, or a
        damage, light, launcher, sprint-throw, combat rule, stock-fire, bot-fire or round event line was
        written (a step of a slow weapon, of many light rounds, of a fire grenade, of many combat tries or of a
        stock bot takes longer than the step limit)."""
        if PLUGIN_LINE not in line:
            return False
        self.last_line = line
        if self.first_at is None:
            self.first_at = now
        if STEP_END not in line:
            kinds = (
                DAMAGE_LINE,
                DAMAGE_SHOT_LINE,
                DAMAGE_WALL_LINE,
                DAMAGE_SIDE_LINE,
                LIGHT_LINE,
                LAUNCHER_LINE,
                SPRINT_THROW_LINE,
            )
            return any(
                kind in line for kind in (*kinds, *COMBAT_LINES, STOCK_FIRE_LINE, BOT_FIRE_LINE, ROUND_EVENT_LINE)
            )
        self.last_step_at = now
        fields = dict(part.split("=", 1) for part in line.split(STEP_END, 1)[1].split() if "=" in part)
        self.step = f"{fields.get('name', '?')} weapon={fields.get('weapon', '?')} status={fields.get('status', '?')}"
        return True

    def where(self) -> str:
        """The last step that ended and the plugin's last line."""
        step = f"after step {self.step}" if self.step else "before the first step ended"
        return f"{step}; last plugin line: {self.last_line if self.last_line is not None else 'none'}"

    def timeout_error(self, seconds: float) -> str:
        """Why the run timed out when no step ended in time."""
        return f"no step ended within {seconds:g} s, {self.where()}"


def run_files(name: str) -> tuple[str, str]:
    """The game log and the console file one run leaves in the build folder."""
    return f"engine-{name}.log", f"engine-{name}-console.txt"


def check_weapons(weapons: Mapping[str, str]) -> list[str]:
    """The weapon classnames of a class table, sorted; raises ``EngineCheckError`` on a bad table."""
    if not weapons:
        raise EngineCheckError("the weapon table is empty")
    if len(weapons) > MAX_WEAPONS:
        # The aim run gives every weapon to one round server.
        raise EngineCheckError(f"the weapon table has {len(weapons)} weapons; the limit is {MAX_WEAPONS}")
    for weapon, weapon_class in weapons.items():
        check_weapon_name(weapon)
        if weapon_class not in WEAPON_CLASSES:
            raise EngineCheckError(f"weapon {weapon!r} has class {weapon_class!r}; the classes are {WEAPON_CLASSES}")
    return sorted(weapons)


def class_slots_value(weapons: Sequence[str], slots: Mapping[str, tuple[int, int]] | None) -> str:
    """The value of ``mapgen_puppet_measure_classes``: ``weapon=squad:slot`` for each of ``weapons`` that a
    Security class can carry, in the order of ``weapons``; empty when the theater was not read (``None``)."""
    if slots is None:
        return ""
    return ",".join(f"{weapon}={slots[weapon][0]}:{slots[weapon][1]}" for weapon in weapons if weapon in slots)


@dataclass(frozen=True)
class DamageWork:
    """What the damage lane measures: ``weapon=ammo`` pairs, the armour items the target wears in turn, the
    Security squad slot of each pair's weapon (empty when the theater was not read), and the weapons that
    cycle by hand (``STEP_COST_SECONDS["damage_manual"]``)."""

    pairs: tuple[tuple[str, str], ...]
    armour: tuple[str, ...]
    slots: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    manual: frozenset[str] = frozenset()
    # The distances of the tries in units; empty keeps the plugin's default.
    distances: tuple[int, ...] = ()
    # The shots at the chest of each try; none tries each hit group until it is hit.
    shots: int | None = None
    # Fire at the fixture's wall stations (an open lane and wood walls of two thicknesses), and at a prone target
    # seen from its side, in place of the
    # tries at the distances and with the armour.
    walls: bool = False

    def __post_init__(self) -> None:
        if self.walls and (self.armour or self.distances):
            raise EngineCheckError("the wall tries of the damage lane take no armour items and no distances")
        if len(self.distances) > MAX_DAMAGE_DISTANCES or not all(0 < d <= MAX_DAMAGE_DISTANCE for d in self.distances):
            raise EngineCheckError(
                f"the damage lane takes at most {MAX_DAMAGE_DISTANCES} distances of 1 to {MAX_DAMAGE_DISTANCE} "
                f"units: {list(self.distances)}"
            )
        if self.shots is not None and not 0 < self.shots <= MAX_DAMAGE_SHOTS:
            raise EngineCheckError(f"the damage lane takes 1 to {MAX_DAMAGE_SHOTS} shots a try: {self.shots}")
        if not self.pairs:
            raise EngineCheckError(
                "the damage lane has no weapon=ammo pair: no Security class of the theater lists a weapon that "
                "fires bullets; name the weapons in damage_weapons"
            )
        if len(self.armour) > MAX_DAMAGE_ARMOUR:
            raise EngineCheckError(
                f"the damage lane takes at most {MAX_DAMAGE_ARMOUR} armour items: {len(self.armour)}"
            )
        if len(self.pairs) > MAX_DAMAGE_PAIRS:
            raise EngineCheckError(f"the damage lane takes at most {MAX_DAMAGE_PAIRS} pairs: {len(self.pairs)}")
        damage_groups(self)

    def pair_seconds(self, weapon: str) -> float:
        """The planned wall seconds of one pair of ``weapon``: one try with no armour and one with each item."""
        step = "damage_manual" if weapon in self.manual else DAMAGE_RUN
        return (1 + len(self.armour)) * STEP_COST_SECONDS[step] * self.distance_scale()

    def distance_scale(self) -> float:
        """The planned cost of this work's distances: ``STEP_COST_SECONDS`` was measured at the default ones."""
        return (len(self.distances) or DEFAULT_DAMAGE_DISTANCES) / DEFAULT_DAMAGE_DISTANCES


def damage_groups(work: DamageWork) -> list[list[tuple[str, str]]]:
    """The pairs of each damage run, sorted: the fewest runs of at most ``DAMAGE_PAIRS_PER_RUN`` pairs whose
    planned time stays within ``DAMAGE_RUN_SECONDS``.

    The pairs go longest first, each to the run with the least planned time that has room (ties to the lower
    run). A pair too long for any run alone gets a run of its own.
    """
    order = sorted(work.pairs, key=lambda pair: (-work.pair_seconds(pair[0]), pair))
    fewest = -(-len(order) // DAMAGE_PAIRS_PER_RUN)
    for count in range(fewest, min(len(order), MAX_DAMAGE_RUNS) + 1):
        groups: list[list[tuple[str, str]]] = [[] for _ in range(count)]
        load = [float(RUN_START_SECONDS)] * count
        for pair in order:
            run = min((n for n in range(count) if len(groups[n]) < DAMAGE_PAIRS_PER_RUN), key=lambda n: (load[n], n))
            groups[run].append(pair)
            load[run] += work.pair_seconds(pair[0])
        if all(seconds <= DAMAGE_RUN_SECONDS or len(group) == 1 for seconds, group in zip(load, groups, strict=True)):
            return [sorted(group) for group in groups]
    raise EngineCheckError(
        f"the damage pairs do not fit in {MAX_DAMAGE_RUNS} runs of at most {DAMAGE_RUN_SECONDS} planned seconds"
    )


def check_weapon_name(weapon: str) -> None:
    """Raise ``EngineCheckError`` unless ``weapon`` reads as a weapon classname."""
    if not weapon.startswith("weapon_") or not weapon[len("weapon_") :].replace("_", "").isalnum() or len(weapon) > 64:
        raise EngineCheckError(f"{weapon!r} is not a weapon classname")


@dataclass(frozen=True)
class MagazineSequence:
    """What the magazine run does: ``weapon`` plays ``pattern`` once with no upgrade, then once with each of
    ``upgrades`` (theater upgrade names) installed alone. A pattern entry is ``fire N`` (N rounds, 1 to
    ``MAX_PATTERN_ROUNDS``) or ``reload`` (press reload and wait for the end of the reload)."""

    weapon: str
    upgrades: tuple[str, ...] = ()
    pattern: tuple[str, ...] = DEFAULT_PATTERN

    def __post_init__(self) -> None:
        check_weapon_name(self.weapon)
        if len(self.upgrades) > MAX_SEQUENCE_UPGRADES:
            raise EngineCheckError(
                f"the magazine run takes at most {MAX_SEQUENCE_UPGRADES} upgrades: {len(self.upgrades)}"
            )
        if len(set(self.upgrades)) != len(self.upgrades):
            raise EngineCheckError(f"the magazine run names an upgrade twice: {list(self.upgrades)}")
        for name in self.upgrades:
            if THEATER_NAME.fullmatch(name) is None:
                raise EngineCheckError(f"upgrade {name!r} must be 1 to 64 letters, digits or underscores")
        if not 1 <= len(self.pattern) <= MAX_PATTERN:
            raise EngineCheckError(f"the pattern has {len(self.pattern)} entries; it takes 1 to {MAX_PATTERN}")
        for entry in self.pattern:
            fire = _PATTERN_FIRE.fullmatch(entry)
            if entry != "reload" and (fire is None or int(fire[1]) > MAX_PATTERN_ROUNDS):
                raise EngineCheckError(
                    f"pattern entry {entry!r} is neither 'reload' nor 'fire N' with N from 1 to {MAX_PATTERN_ROUNDS}"
                )
        if "reload" not in self.pattern:
            raise EngineCheckError("the pattern has no reload, so the run would log no magazines")

    def check_theater(self, weapons: Sequence[str], upgrades: Sequence[str]) -> None:
        """Raise ``EngineCheckError`` when the theater the server plays, with these weapon and upgrade names,
        lacks the weapon or one of the upgrades: the run would otherwise install nothing and measure the
        weapon without it."""
        if self.weapon.lower() not in {name.lower() for name in weapons}:
            raise EngineCheckError(f"weapon {self.weapon!r} is not in the theater the server plays")
        known = {name.lower() for name in upgrades}
        unknown = [name for name in self.upgrades if name.lower() not in known]
        if unknown:
            raise EngineCheckError(f"unknown upgrade {', '.join(unknown)}: not in the theater the server plays")

    def run(self) -> EngineRun:
        """The magazine run of the check."""
        return EngineRun(
            name=MAGAZINE_RUN,
            puppets=MEASURE_PUPPETS,
            convars=(
                ("mapgen_puppet_measure", "1"),
                ("mapgen_puppet_measure_steps", MAGAZINE_STEP),
                ("mapgen_puppet_measure_weapons", self.weapon),
                ("mapgen_puppet_measure_sequence_upgrades", ",".join(self.upgrades)),
                ("mapgen_puppet_measure_sequence_pattern", ",".join(self.pattern)),
            ),
        )


def grenades_of(theater: Theater) -> dict[str, bool]:
    """The grenades of the theater: each weapon, by name in lower case, whose ``weapon_class`` is a grenade's,
    with whether its explosive leaves a burning area."""

    def definitions(section_name: str) -> list[Node]:
        section = theater.root.child(section_name)
        return [] if section is None or section.value is not None else resolve_imports(section)

    burning: set[str] = set()
    for explosive in definitions("explosives"):
        try:
            seconds = float(explosive.leaf(BURNING_KEY) or 0.0)
        except ValueError:
            seconds = 0.0
        if seconds > 0.0:
            burning.add(explosive.name.lower())
    found: dict[str, bool] = {}
    for weapon in definitions("weapons"):
        if not (weapon.leaf("weapon_class") or "").lower().startswith(GRENADE_CLASS_PREFIX):
            continue
        block = weapon.child("explosives")
        entity = block.leaf("entity") if block is not None else None
        found[weapon.name.lower()] = (entity or "").lower() in burning
    return found


@dataclass(frozen=True)
class ReloadPressWork:
    """The steps of ``RELOAD_PRESS_STEPS`` a check adds: ``grenades`` are the throwables of the
    ``sprint_release_throw`` step and ``weapons`` the rifles of the ``underbarrel_reload`` step."""

    steps: tuple[str, ...]
    grenades: tuple[str, ...] = ()
    weapons: tuple[str, ...] = ()
    # Those of ``grenades`` that leave a fire by the server's theater; ``check_theater`` finds them.
    fire: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = [step for step in self.steps if step not in RELOAD_PRESS_STEPS]
        if unknown:
            raise EngineCheckError(f"unknown measure step {', '.join(unknown)}; the steps are {RELOAD_PRESS_STEPS}")
        for step, what, names in (
            (SPRINT_THROW_STEP, "grenades", self.grenades),
            (UNDERBARREL_STEP, "weapons", self.weapons),
        ):
            if names and step not in self.steps:
                raise EngineCheckError(f"measure {what} need the measure step {step}")
            if step in self.steps and not names:
                raise EngineCheckError(f"the measure step {step} needs measure {what}")
        for listed in (self.steps, self.grenades, self.weapons):
            if len(set(listed)) != len(listed):
                raise EngineCheckError(f"a name is given twice: {list(listed)}")
        for name in (*self.grenades, *self.weapons):
            check_weapon_name(name)
        if len(self.grenades) > MAX_SPRINT_THROWABLES:
            raise EngineCheckError(f"a check takes at most {MAX_SPRINT_THROWABLES} grenades: {len(self.grenades)}")
        others = [name for name in self.weapons if name not in UNDERBARREL_HOSTS]
        if others:
            raise EngineCheckError(
                f"no underbarrel launcher is known for {', '.join(others)}; the rifles are {UNDERBARREL_HOSTS}"
            )

    def check_theater(self, theater: Theater) -> ReloadPressWork:
        """This work with the grenades that burn by the theater the server plays. Raises ``EngineCheckError``
        when the theater lacks a named grenade or rifle, or a named grenade is not one: each of its tries would
        fail after minutes of play."""
        known = {record.name.lower() for record in records(theater)["weapons"]}
        unknown = [name for name in (*self.grenades, *self.weapons) if name.lower() not in known]
        if unknown:
            raise EngineCheckError(f"{', '.join(unknown)}: not in the theater the server plays")
        burns = grenades_of(theater)
        others = [name for name in self.grenades if name.lower() not in burns]
        if others:
            raise EngineCheckError(f"{', '.join(others)}: not a grenade in the theater the server plays")
        return replace(self, fire=frozenset(name for name in self.grenades if burns[name.lower()]))

    def runs(self) -> list[EngineRun]:
        """One sprint-throw run for each grenade by name, then the underbarrel run of every rifle."""
        planned = [
            (f"{SPRINT_THROW_RUN}-{number}", SPRINT_THROW_STEP, "mapgen_puppet_measure_grenades", grenade)
            for number, grenade in enumerate(sorted(self.grenades), start=1)
        ]
        if self.weapons:
            rifles = ",".join(sorted(self.weapons))
            planned.append((UNDERBARREL_RUN, UNDERBARREL_STEP, "mapgen_puppet_measure_weapons", rifles))
        return [
            EngineRun(
                name=name,
                puppets=MEASURE_PUPPETS,
                convars=(("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_steps", step), (setting, value)),
                burns=value in self.fire,
            )
            for name, step, setting, value in planned
        ]


@dataclass(frozen=True)
class CombatRuleWork:
    """The steps of ``COMBAT_RULE_STEPS`` a check adds. ``armour`` is the gear item that the runner wears in
    the armoured tries of the ``hit_slow`` step: which items are heavy armour depends on the theater."""

    steps: tuple[str, ...]
    armour: str | None = None

    def __post_init__(self) -> None:
        unknown = [step for step in self.steps if step not in COMBAT_RULE_STEPS]
        if unknown:
            raise EngineCheckError(f"unknown measure step {', '.join(unknown)}; the steps are {COMBAT_RULE_STEPS}")
        if len(set(self.steps)) != len(self.steps):
            raise EngineCheckError(f"a name is given twice: {list(self.steps)}")
        if self.armour is not None:
            if THEATER_NAME.fullmatch(self.armour) is None:
                raise EngineCheckError(f"measure armour {self.armour!r} must be 1 to 64 letters, digits or underscores")
            if HIT_SLOW_STEP not in self.steps:
                raise EngineCheckError(f"measure armour needs the measure step {HIT_SLOW_STEP}")
        elif HIT_SLOW_STEP in self.steps:
            raise EngineCheckError(f"the measure step {HIT_SLOW_STEP} needs measure armour")

    def check_theater(self, weapons: Sequence[str], gear: Sequence[str]) -> None:
        """Raise ``EngineCheckError`` when the theater the server plays, with these weapon and gear names,
        lacks something a step uses: each of its tries would fail after minutes of play."""
        needed = {HIT_SLOW_STEP: (COMBAT_WEAPON,), SPAWN_PROTECTION_STEP: (COMBAT_WEAPON, COMBAT_GRENADE)}
        known = {name.lower() for name in weapons}
        used = sorted({name for step in self.steps for name in needed.get(step, ())})
        missing = [name for name in used if name.lower() not in known]
        if self.armour is not None and self.armour.lower() not in {name.lower() for name in gear}:
            missing.append(self.armour)
        if missing:
            raise EngineCheckError(f"{', '.join(missing)}: not in the theater the server plays")

    def runs(self) -> list[EngineRun]:
        """One run for each step, in the order of ``COMBAT_RULE_STEPS``."""

        def convars(step: str, *settings: tuple[str, str]) -> tuple[tuple[str, str], ...]:
            return (("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_steps", step), *settings)

        runs = {
            HIT_SLOW_STEP: EngineRun(
                name=HIT_SLOW_RUN,
                puppets=1,
                insurgents=1,
                convars=convars(
                    HIT_SLOW_STEP,
                    ("mapgen_puppet_measure_hit_slow", COMBAT_WEAPON),
                    ("mapgen_puppet_measure_hit_slow_armour", self.armour or ""),
                ),
            ),
            SPAWN_PROTECTION_STEP: EngineRun(
                name=SPAWN_PROTECTION_RUN,
                puppets=2,
                insurgents=1,
                convars=convars(SPAWN_PROTECTION_STEP, ("mapgen_puppet_measure_spawn_protection", COMBAT_WEAPON)),
            ),
            BOT_DAMAGE_STEP: EngineRun(
                name=BOT_DAMAGE_RUN,
                puppets=1,
                bots=BOT_DAMAGE_BOTS,
                convars=convars(BOT_DAMAGE_STEP, ("mapgen_puppet_measure_bot_damage", ",".join(BOT_DAMAGE_VALUES))),
            ),
        }
        return [runs[step] for step in COMBAT_RULE_STEPS if step in self.steps]


def measure_step_work(
    steps: Sequence[str], grenades: Sequence[str], weapons: Sequence[str], armour: str | None
) -> tuple[ReloadPressWork, CombatRuleWork]:
    """The runs that the measure steps of a request ask for; raises ``EngineCheckError`` when one cannot run."""
    unknown = [step for step in steps if step not in MEASURE_STEPS]
    if unknown:
        raise EngineCheckError(f"unknown measure step {', '.join(unknown)}; the steps are {MEASURE_STEPS}")
    return (
        ReloadPressWork(tuple(step for step in steps if step in RELOAD_PRESS_STEPS), tuple(grenades), tuple(weapons)),
        CombatRuleWork(tuple(step for step in steps if step in COMBAT_RULE_STEPS), armour),
    )


def _damage_runs(work: DamageWork) -> list[EngineRun]:
    """The damage runs of :func:`damage_groups`, numbered from 1."""
    runs = []
    shots = WALL_SHOTS if work.walls and work.shots is None else work.shots
    for number, pairs in enumerate(damage_groups(work), start=1):
        weapons = [weapon for weapon, _ in pairs]
        runs.append(
            EngineRun(
                name=f"{DAMAGE_RUN}-{number}",
                puppets=2,
                convars=(
                    ("mapgen_puppet_measure", "1"),
                    ("mapgen_puppet_measure_steps", DAMAGE_RUN),
                    ("mapgen_puppet_measure_damage", ",".join(f"{weapon}={ammo}" for weapon, ammo in pairs)),
                    ("mapgen_puppet_measure_armour", ",".join(work.armour)),
                    ("mapgen_puppet_measure_weapons", ",".join(weapons)),
                    ("mapgen_puppet_measure_classes", class_slots_value(weapons, work.slots or None)),
                    *(
                        [("mapgen_puppet_measure_damage_distances", ",".join(map(str, work.distances)))]
                        if work.distances
                        else []
                    ),
                    *([("mapgen_puppet_measure_damage_shots", str(shots))] if shots is not None else []),
                    *([("mapgen_puppet_measure_damage_walls", "1")] if work.walls else []),
                ),
            )
        )
    return runs


def _measure_run(
    name: str,
    steps: Sequence[str],
    weapons: Sequence[str],
    kit: Sequence[str],
    slots: Mapping[str, tuple[int, int]] | None,
) -> EngineRun:
    # The kit tries buy from the whole table: a lane's own weapons may not fill every firearm slot.
    return EngineRun(
        name=name,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(steps)),
            ("mapgen_puppet_measure_weapons", ",".join(weapons)),
            ("mapgen_puppet_measure_kit", ",".join(kit)),
            ("mapgen_puppet_measure_classes", class_slots_value(weapons, slots)),
        ),
    )


def weapon_seconds(weapon_class: str) -> float:
    """The planned seconds of every weapon step of one weapon of ``weapon_class``."""
    scale = CLASS_SCALE.get(weapon_class, 1.0)
    return sum(STEP_COST_SECONDS[step] * (scale if step in SCALED_STEPS else 1.0) for step in WEAPON_STEPS)


def _split_measure_work(weapons: Mapping[str, str]) -> list[tuple[list[str], list[str]]]:
    """The ``(body steps, weapons)`` of each measurement lane, balanced by ``STEP_COST_SECONDS``.

    The fixed runs have their own lanes; the other lanes share the weapons and the
    body steps, longest first, each going to the lane with the least work so far (ties go to the lower
    lane). A body step goes only to a lane that has a weapon, because a run needs one.
    """
    count = min(MEASURE_LANES, len(weapons))
    load = [float(RUN_START_SECONDS)] * count
    lane_weapons: list[list[str]] = [[] for _ in range(count)]
    for name in sorted(weapons, key=lambda name: (-weapon_seconds(weapons[name]), name)):
        lane = min(range(count), key=lambda n: (load[n], n))
        lane_weapons[lane].append(name)
        load[lane] += weapon_seconds(weapons[name])
    bodies: list[list[str]] = [[] for _ in range(count)]
    for step in sorted(BODY_STEPS, key=lambda step: (-STEP_COST_SECONDS[step], step)):
        lane = min((n for n in range(count) if lane_weapons[n]), key=lambda n: (load[n], n))
        bodies[lane].append(step)
        load[lane] += STEP_COST_SECONDS[step]
    return [(body, sorted(names)) for body, names in zip(bodies, lane_weapons, strict=True)]


def plan(
    weapons: Mapping[str, str],
    slots: Mapping[str, tuple[int, int]] | None = None,
    damage: DamageWork | None = None,
    magazine: MagazineSequence | None = None,
    light_rounds: int | None = None,
    *,
    cache: bool = False,
    burst: bool = False,
    reload_press: ReloadPressWork | None = None,
    ammo: bool = False,
    combat: CombatRuleWork | None = None,
    stock_fire: bool = False,
    movement: bool = False,
    bot_fire: bool = False,
) -> list[list[EngineRun]]:
    """The lanes of one check; each lane is a list of runs played one after the other.

    ``slots`` gives the Security squad slot whose class can carry each weapon
    (:func:`mapgen.build.theater_classes.weapon_slots`), or ``None`` when the theater was not read.
    ``damage`` adds the damage runs and ``magazine`` the magazine run, each put on the lane with the least
    planned time so far. ``light_rounds`` sets the rounds of light tries; ``None`` keeps the plugin's
    ``LIGHT_DEFAULT_ROUNDS``. ``cache`` adds the two cache runs after the light runs. ``burst`` adds the burst
    run of every weapon of the table and the view-kick run, each on the lane with the least planned time so far.
    ``reload_press`` adds the sprint-throw and underbarrel runs last, each on the lane with the least planned
    time so far. ``ammo`` adds the ammunition run, ``combat`` the combat rule runs, ``stock_fire`` the
    stock-fire run, ``movement`` the movement run and ``bot_fire`` the bot-fire run after them, in the same way.
    """
    names = check_weapons(weapons)
    light = _light_runs(light_rounds)
    lanes = [
        [_measure_run(f"measure-{number}", (*bodies, *WEAPON_STEPS), lane_weapons, names, slots)]
        for number, (bodies, lane_weapons) in enumerate(_split_measure_work(weapons), start=1)
        if lane_weapons
    ]
    aim = EngineRun(
        name=AIM_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_wall", "1"),
            ("mapgen_puppet_measure_wall_angles", ",".join(AIM_VIEWS)),
            ("mapgen_puppet_measure_wall_rounds", str(AIM_ROUNDS)),
            ("mapgen_puppet_measure_wall_stances", AIM_STANCES),
            ("mapgen_puppet_measure_weapons", ",".join(names)),
        ),
    )
    aim_range = EngineRun(
        name=AIM_RANGE_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_aim_range", "1"),
            ("mapgen_puppet_measure_weapons", aim_range_weapon(weapons)),
        ),
        files=((AIM_RANGE_OFFSETS, offsets_text(draw_aim_offsets())),),
    )
    fire_control = EngineRun(
        name=FIRE_CONTROL_RUN,
        puppets=FIRE_CONTROL_PUPPETS,
        convars=(("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_fire_control", "1")),
    )
    grenade = EngineRun(
        name=GRENADE_RUN,
        puppets=GRENADE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(GRENADE_STEPS)),
            ("mapgen_puppet_measure_grenades", ",".join(THROWABLES)),
            ("mapgen_puppet_measure_fire", ",".join(FIRE_THROWABLES)),
        ),
    )
    pickup = EngineRun(
        name=PICKUP_RUN,
        puppets=PICKUP_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(PICKUP_STEPS)),
            ("mapgen_puppet_measure_pickup", ",".join(PICKUP_ITEMS)),
            ("mapgen_puppet_measure_pickup_held", PICKUP_HELD),
            ("mapgen_puppet_measure_pickup_life", ",".join(PICKUP_LIFE)),
            ("mapgen_puppet_measure_pickup_carried", ",".join(PICKUP_CARRIED)),
            ("mapgen_puppet_measure_flash", FLASHBANG),
            ("mapgen_puppet_measure_bounce", ",".join(BOUNCE_THROWABLES)),
        ),
    )
    # The fixed runs share three lanes by their measured play times with the server start: pickup 246 s and
    # suppression 74 s; grenade 252 s and light 67 s; aim 104 s, ladder 89 s, aim-distance 79 s and fire-control
    # 45 s. That is about 320 s each, beside measure-1 (314 s) and measure-2 (280 s). Every run still has a
    # round server of its own. ``planned_seconds`` places only the runs that a check asks for.
    ladder = _measure_run(LADDER_RUN, LADDER_STEPS, [aim_range_weapon(weapons)], names, slots)
    lanes.append([pickup, _suppression_run()])
    lanes.append([grenade, light[0]])
    lanes.append([aim, ladder, aim_range, fire_control])
    # The further light runs of a check that asks for many rounds, then the cache runs.
    for run in [*light[1:], *(_cache_runs() if cache else [])]:
        shortest = min(range(len(lanes)), key=lambda n: (planned_seconds(lanes[n], weapons, damage), n))
        lanes[shortest].append(run)
    for run in _damage_runs(damage) if damage is not None else []:
        shortest = min(range(len(lanes)), key=lambda n: (planned_seconds(lanes[n], weapons, damage), n))
        lanes[shortest].append(run)
    for run in [_burst_run(names), _view_kick_run()] if burst else []:
        shortest = min(range(len(lanes)), key=lambda n: (planned_seconds(lanes[n], weapons, damage), n))
        lanes[shortest].append(run)
    if magazine is not None:
        shortest = min(range(len(lanes)), key=lambda n: (planned_seconds(lanes[n], weapons, damage), n))
        lanes[shortest].append(magazine.run())
    asked = [
        *(reload_press.runs() if reload_press is not None else []),
        *([ammo_run()] if ammo else []),
        *(combat.runs() if combat is not None else []),
        *([stock_fire_run()] if stock_fire else []),
        *([movement_run()] if movement else []),
        *([bot_fire_run()] if bot_fire else []),
    ]
    for run in asked:
        shortest = min(range(len(lanes)), key=lambda n: (planned_seconds(lanes[n], weapons, damage), n))
        lanes[shortest].append(run)
    return lanes


def check_ammo_theater(weapons: Sequence[str], gear: Sequence[str]) -> None:
    """Raise ``EngineCheckError`` when the theater the server plays, with these weapon and gear names, lacks a
    weapon of the ammunition run or its vest: each of its tries would fail after minutes of play."""
    known = {name.lower() for name in (*weapons, *gear)}
    named = (*AMMO_DRY, *AMMO_HOLD, *AMMO_SPARES, *(name for pair in AMMO_PICKUPS for name in pair), AMMO_VEST)
    unknown = [name for name in dict.fromkeys(named) if name not in known]
    if unknown:
        raise EngineCheckError(f"the ammunition run needs {', '.join(unknown)}: not in the theater the server plays")


def ammo_run() -> EngineRun:
    """The ammunition run: every step of ``AMMO_STEPS`` with its fixed weapons."""
    return EngineRun(
        name=AMMO_RUN,
        puppets=PICKUP_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(AMMO_STEPS)),
            ("mapgen_puppet_measure_ammo_dry", ",".join(AMMO_DRY)),
            ("mapgen_puppet_measure_ammo_hold", ",".join(AMMO_HOLD)),
            ("mapgen_puppet_measure_ammo_spares", ",".join(AMMO_SPARES)),
            ("mapgen_puppet_measure_ammo_vest", AMMO_VEST),
            ("mapgen_puppet_measure_ammo_pickup", ",".join(f"{picked}={carried}" for picked, carried in AMMO_PICKUPS)),
        ),
    )


def stock_fire_run() -> EngineRun:
    """The stock-fire run: one stock bot with the servers' bot settings, and the puppet it fires at."""
    return EngineRun(
        name=STOCK_FIRE_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_steps", STOCK_FIRE_STEP)),
        files=((BOT_SETTINGS_FILE, settings_text()),),
        bots=LIGHT_BOTS,
    )


def check_movement_theater(weapons: Sequence[str]) -> None:
    """Raise ``EngineCheckError`` when the theater the server plays, with these weapon names, lacks a weapon of
    the movement run: each of its tries would fail after minutes of play."""
    known = {name.lower() for name in weapons}
    unknown = [name for name in MOVEMENT_WEAPONS if name not in known]
    if unknown:
        raise EngineCheckError(f"the movement run needs {', '.join(unknown)}: not in the theater the server plays")


def movement_run() -> EngineRun:
    """The movement run: the movement step with its fixed weapons."""
    return EngineRun(
        name=MOVEMENT_RUN,
        puppets=MOVEMENT_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", MOVEMENT_STEP),
            ("mapgen_puppet_measure_movement", ",".join(MOVEMENT_WEAPONS)),
        ),
    )


def check_bot_fire_theater(weapons: Sequence[str]) -> None:
    """Raise ``EngineCheckError`` when the theater the server plays, with these weapon names, lacks the bot's gun."""
    if BOT_FIRE_WEAPON not in {name.lower() for name in weapons}:
        raise EngineCheckError(f"the bot-fire run needs {BOT_FIRE_WEAPON}: not in the theater the server plays")


def round_rules_run() -> EngineRun:
    """The round-rules run: every case of ``mapgen.build.round_rules``, with puppets of both teams."""
    return EngineRun(
        name=ROUND_RULES_RUN,
        puppets=ROUND_RULES_PUPPETS,
        convars=(("mapgen_puppet_measure", "1"), ("mapgen_puppet_measure_round_rules", "1")),
        insurgents=ROUND_RULES_INSURGENTS,
    )


def counterattack_run() -> EngineRun:
    """The counterattack run: the round-rules run's puppets and map, with the counterattack-start tries."""
    run = round_rules_run()
    return replace(run, name=COUNTERATTACK_RUN, convars=(*run.convars, ("mapgen_puppet_measure_counterattack", "1")))


def bot_fire_run() -> EngineRun:
    """The bot-fire run: one puppet and the one stock bot that fires at it, with the settings of our servers."""
    return EngineRun(
        name=BOT_FIRE_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", BOT_FIRE_STEP),
            ("mapgen_puppet_measure_bot_fire", BOT_FIRE_WEAPON),
            ("mapgen_puppet_measure_bot_fire_difficulty", str(BOT_FIRE_DIFFICULTY)),
        ),
        files=((BOT_SETTINGS_FILE, settings_text(without=BOT_FIRE_LEFT_OUT)),),
        bots=BOT_FIRE_BOTS,
    )


def _light_runs(rounds: int | None) -> list[EngineRun]:
    """The light runs that play ``rounds`` rounds of light tries, at most ``LIGHT_ROUNDS_PER_RUN`` each and
    as even as can be; ``None`` is one run of the plugin's ``LIGHT_DEFAULT_ROUNDS``."""
    if rounds is not None and not 1 <= rounds <= MAX_LIGHT_ROUNDS:
        raise EngineCheckError(f"light rounds must be 1 to {MAX_LIGHT_ROUNDS}, got {rounds}")
    count = 1 if rounds is None else -(-rounds // LIGHT_ROUNDS_PER_RUN)
    runs = []
    for index in range(count):
        convars: tuple[tuple[str, str], ...] = (
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_steps", ",".join(LIGHT_STEPS)),
        )
        if rounds is not None:
            share = rounds // count + (1 if index < rounds % count else 0)
            convars = (*convars, ("mapgen_puppet_measure_light_rounds", str(share)))
        name = LIGHT_RUN if index == 0 else f"{LIGHT_RUN}-{index + 1}"
        runs.append(EngineRun(name=name, puppets=MEASURE_PUPPETS, convars=convars, bots=LIGHT_BOTS))
    return runs


def _suppression_run() -> EngineRun:
    """The suppression run: the measuring puppet and the puppet it fires past."""
    convars = (
        ("mapgen_puppet_measure", "1"),
        ("mapgen_puppet_measure_steps", ",".join(SUPPRESSION_STEPS)),
        ("mapgen_puppet_measure_suppression", SUPPRESSION_WEAPON),
    )
    return EngineRun(name=SUPPRESSION_RUN, puppets=SUPPRESSION_PUPPETS, convars=convars)


def _burst_run(names: Sequence[str]) -> EngineRun:
    """The burst run: one puppet that holds fire at each wall of the aim-distance test with each weapon."""
    # The plugin takes the distances of the walls from the first column; the offsets are not used.
    wall_lines = offsets_text([(distance, 0.0, 0.0) for distance in AIM_RANGE_DISTANCES])
    return EngineRun(
        name=AIM_BURST_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_burst", "1"),
            ("mapgen_puppet_measure_weapons", ",".join(names)),
        ),
        files=((AIM_RANGE_OFFSETS, wall_lines),),
    )


def _view_kick_run() -> EngineRun:
    """The view-kick run: bursts that leave the view alone after their first round."""
    return EngineRun(
        name=VIEW_KICK_RUN,
        puppets=MEASURE_PUPPETS,
        convars=(
            ("mapgen_puppet_measure", "1"),
            ("mapgen_puppet_measure_burst", "1"),
            ("mapgen_puppet_measure_burst_free", "1"),
            ("mapgen_puppet_measure_weapons", ",".join(VIEW_KICK_WEAPONS)),
        ),
        files=((AIM_RANGE_OFFSETS, offsets_text([(VIEW_KICK_DISTANCE, 0.0, 0.0)])),),
    )


def _cache_runs() -> list[EngineRun]:
    """The cache run: one puppet on Security."""
    convars = (
        ("mapgen_puppet_measure", "1"),
        ("mapgen_puppet_measure_steps", ",".join(CACHE_STEPS)),
        ("mapgen_puppet_measure_cache_blast", ",".join(CACHE_BLAST)),
        ("mapgen_puppet_measure_cache_fire", ",".join(CACHE_FIRE)),
    )
    return [EngineRun(name=CACHE_ATTACKER_RUN, puppets=MEASURE_PUPPETS, convars=convars)]


# The planned play of the runs whose work does not depend on the weapons.
FIXED_RUN_SECONDS = {
    AIM_RUN: AIM_SECONDS,
    AIM_RANGE_RUN: AIM_RANGE_SECONDS,
    FIRE_CONTROL_RUN: FIRE_CONTROL_SECONDS,
    GRENADE_RUN: GRENADE_SECONDS,
    PICKUP_RUN: PICKUP_SECONDS + FLASH_SECONDS + BOUNCE_SECONDS,
    LIGHT_RUN: LIGHT_SECONDS,
    CACHE_ATTACKER_RUN: CACHE_SECONDS,
    SUPPRESSION_RUN: SUPPRESSION_SECONDS,
    AMMO_RUN: AMMO_SECONDS,
    HIT_SLOW_RUN: STEP_COST_SECONDS[HIT_SLOW_STEP],
    SPAWN_PROTECTION_RUN: STEP_COST_SECONDS[SPAWN_PROTECTION_STEP],
    BOT_DAMAGE_RUN: STEP_COST_SECONDS[BOT_DAMAGE_STEP],
    STOCK_FIRE_RUN: STOCK_FIRE_SECONDS,
    VIEW_KICK_RUN: VIEW_KICK_SECONDS,
    MOVEMENT_RUN: MOVEMENT_SECONDS,
    BOT_FIRE_RUN: BOT_FIRE_SECONDS,
    ROUND_RULES_RUN: ROUND_RULES_SECONDS,
    COUNTERATTACK_RUN: COUNTERATTACK_SECONDS,
}


def planned_seconds(lane: Sequence[EngineRun], weapons: Mapping[str, str], damage: DamageWork | None = None) -> float:
    """The planned wall seconds of a lane, from ``STEP_COST_SECONDS`` and the run costs; ``damage`` names
    the weapons of the damage runs that cycle by hand."""
    total = 0.0
    for run in lane:
        total += RUN_START_SECONDS
        convars = dict(run.convars)
        if run.name == LIGHT_RUN or run.name.startswith(f"{LIGHT_RUN}-"):
            rounds = int(convars.get("mapgen_puppet_measure_light_rounds", LIGHT_DEFAULT_ROUNDS))
            total += LIGHT_SECONDS * rounds / LIGHT_DEFAULT_ROUNDS
        elif run.name == AIM_BURST_RUN:
            total += AIM_BURST_SECONDS * len(convars["mapgen_puppet_measure_weapons"].split(","))
        elif run.name in FIXED_RUN_SECONDS:
            total += FIXED_RUN_SECONDS[run.name]
        elif run.name.startswith(f"{DAMAGE_RUN}-"):
            armour = len([name for name in convars["mapgen_puppet_measure_armour"].split(",") if name])
            manual = damage.manual if damage is not None else frozenset()
            scale = damage.distance_scale() if damage is not None else 1.0
            for pair in convars["mapgen_puppet_measure_damage"].split(","):
                step = "damage_manual" if pair.split("=")[0] in manual else DAMAGE_RUN
                total += (1 + armour) * STEP_COST_SECONDS[step] * scale
        elif run.name == MAGAZINE_RUN:
            upgrades = [name for name in convars["mapgen_puppet_measure_sequence_upgrades"].split(",") if name]
            total += (1 + len(upgrades)) * STEP_COST_SECONDS[MAGAZINE_STEP]
        elif run.name.startswith(f"{SPRINT_THROW_RUN}-"):
            total += STEP_COST_SECONDS["sprint_release_throw_fire" if run.burns else SPRINT_THROW_STEP]
        elif run.name == UNDERBARREL_RUN:
            rifles = convars["mapgen_puppet_measure_weapons"].split(",")
            total += len(rifles) * STEP_COST_SECONDS[UNDERBARREL_STEP]
        elif run.name == LADDER_RUN:
            total += sum(STEP_COST_SECONDS[step] for step in LADDER_STEPS)
        else:
            steps = convars["mapgen_puppet_measure_steps"].split(",")
            total += sum(STEP_COST_SECONDS[step] for step in steps if step not in WEAPON_STEPS)
            for weapon in convars["mapgen_puppet_measure_weapons"].split(","):
                total += weapon_seconds(weapons[weapon])
    return total


def step_game_seconds(lines: Sequence[str]) -> dict[str, float]:
    """The game seconds of each measurement step, ``"name weapon"`` to seconds, from the run's log lines.

    The plugin writes a step's try lines and then its step line, so a step lasts from the end of the
    previous step (for the first, from the plugin's first line) to its own step line. Log stamps have
    whole seconds and are wall time, so a step's game time is its stamp difference times ``TIMESCALE``.
    """
    times: dict[str, float] = {}
    began: int | None = None
    for line in lines:
        match = STAMP_PATTERN.match(line)
        if PLUGIN_LINE not in line or match is None:
            continue
        now = int(match["h"]) * 3600 + int(match["m"]) * 60 + int(match["s"])
        if began is None:
            began = now
        if STEP_END in line:
            fields = dict(part.split("=", 1) for part in line.split(STEP_END, 1)[1].split() if "=" in part)
            times[f"{fields.get('name', '?')} {fields.get('weapon', '?')}"] = float((now - began) % 86400 * TIMESCALE)
            began = now
    return times


def missing_steps(run: EngineRun, lines: Sequence[str]) -> list[str]:
    """The steps that ``run`` names in ``mapgen_puppet_measure_steps`` and that wrote no step line.

    A step the plugin never plans writes no line at all, so no golden value fails for it; this is how
    the check notices it.
    """
    named = [step for key, value in run.convars if key == "mapgen_puppet_measure_steps" for step in value.split(",")]
    ended = set()
    for line in lines:
        if PLUGIN_LINE in line and STEP_END in line:
            fields = dict(part.split("=", 1) for part in line.split(STEP_END, 1)[1].split() if "=" in part)
            ended.add(fields.get("name"))
    return [step for step in named if step and step not in ended]


def missing_step_errors(lanes: Sequence[Sequence[EngineRun]], logs: Mapping[str, Sequence[str]]) -> list[str]:
    """One error for each run in ``logs`` (the runs that finished) with planned steps that wrote no step line."""
    errors = []
    for run in (run for lane in lanes for run in lane if run.name in logs):
        missing = missing_steps(run, logs[run.name])
        if missing:
            errors.append(f"{run.name}: planned steps wrote no step line: {', '.join(missing)}")
    return errors


def bot_flag_errors(lanes: Sequence[Sequence[EngineRun]], logs: Mapping[str, Sequence[str]]) -> list[str]:
    """One error for each run in ``logs`` where the game took a puppet for a bot, or could not be asked.

    The plugin's ``bot_flag`` line gives the answer of ``CBasePlayer::IsBot`` for each puppet. For a bot, the
    game turns the bullets by the aim punch. The simulator trains the puppets for bullets that go along the
    view, so a puppet that is a bot plays by other rules than it learned. A log without the line says nothing.
    """
    errors = []
    for run in (run for lane in lanes for run in lane if run.name in logs):
        flagged: dict[str, set[str]] = {}
        for match in filter(None, map(_BOT_FLAG.search, logs[run.name])):
            if match["bot"] != "0":
                flagged.setdefault("bots" if match["bot"] == "1" else "unknown", set()).add(match["uid"])
        if "bots" in flagged:
            uids = ", ".join(sorted(flagged["bots"], key=int))
            errors.append(f"{run.name}: the game takes puppet {uids} for a bot (FL_FAKECLIENT is set)")
        if "unknown" in flagged:
            uids = ", ".join(sorted(flagged["unknown"], key=int))
            errors.append(f"{run.name}: the plugin could not ask whether puppet {uids} is a bot")
    return errors


def failed_steps(measure: Mapping[str, object]) -> list[str]:
    """One line for each step of the ``measure.json`` document ``measure`` with a failed try, with its numbers of
    tries: such a step has fewer values than planned, or none, and the check can still succeed."""
    steps = measure.get("steps")
    return [
        f"{step['name']} {step['weapon'] or 'none'}: {step['failed']} of {step['tries']} tries failed, "
        f"first reason {step['reason']}"
        for step in (steps if isinstance(steps, list) else [])
        if step["status"] == "failed"
    ]


def nav_source_error(vmf: bytes, recorded: bytes) -> str | None:
    """Why the fixture's nav mesh does not fit ``vmf``, naming both hashes; ``None`` when it fits.

    ``recorded`` is the text of the nav's ``NAV_SOURCE_SUFFIX`` file: the hash of the VMF the nav was made
    from. A nav made from another VMF has areas where the map has none, so its bots would walk through walls.
    """
    current = hashlib.sha256(vmf).hexdigest()
    found = _RECORDED_HASH.match(recorded.decode("ascii", errors="replace"))
    if found is None:
        return f"the nav's {MAP_NAME}{NAV_SOURCE_SUFFIX} holds no SHA-256; the VMF's is {current}"
    if found.group(1) != current:
        return (
            f"the nav mesh of {MAP_NAME} was made from the VMF with SHA-256 {found.group(1)}, "
            f"but this VMF has SHA-256 {current}: generate the nav again"
        )
    return None


def bsp_cache_key(vmf: bytes, compile_image: str) -> str:
    """The key of a compiled map in the cache: the SHA-256 of the VMF and of the compile image reference."""
    digest = hashlib.sha256()
    for part in (vmf, compile_image.encode("utf-8")):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def aim_groups(weapons: Mapping[str, str]) -> list[tuple[str, float, float]]:
    """The ``(weapon, pitch, yaw)`` groups the aim run fires at: every weapon at every view."""
    views = [tuple(float(part) for part in view.split()) for view in AIM_VIEWS]
    return [(weapon, pitch, yaw) for weapon in sorted(weapons) for pitch, yaw in views]


def aim_range_weapon(weapons: Mapping[str, str]) -> str:
    """The weapon of the aim-distance test: the first rifle of the table by name, else its first weapon.

    A rifle fires one round per press with little spread of its own, so the rule's spread shows.
    """
    names = check_weapons(weapons)
    return next((name for name in names if weapons[name] == "rifle"), names[0])


def draw_aim_offsets() -> list[tuple[int, float, float]]:
    """The ``(distance, yaw, pitch)`` offsets of the aim-distance test, in degrees, by the brain's rule.

    One ``AimErrors`` seeded with ``AIM_RANGE_SEED`` draws ``AIM_RANGE_SHOTS`` new aim targets at each
    distance of ``AIM_RANGE_DISTANCES``, in that order.
    """
    errors = AimErrors(AIM_RANGE_SEED)
    offsets: list[tuple[int, float, float]] = []
    for distance in AIM_RANGE_DISTANCES:
        for shot in range(AIM_RANGE_SHOTS):
            yaw, pitch = errors.error_for(0, ("aim_range", (distance, shot)), float(distance))
            offsets.append((distance, yaw, pitch))
    return offsets


def offsets_text(offsets: Sequence[tuple[int, float, float]]) -> str:
    """The offsets file the plugin reads: one ``distance yaw pitch`` line per shot, 3 decimals.

    The plugin logs the offsets it applied, and the reader takes those, so the rounding is the same.
    """
    return "".join(f"{distance} {yaw:.3f} {pitch:.3f}\n" for distance, yaw, pitch in offsets)


def aim_range_document(lines: Sequence[str]) -> dict[str, object]:
    """``aim_range.json``: the reader's groups, each axis with the ``aim_std`` of the offsets the brain's rule
    drew for its shots, and the planned distances, so a wall without shots shows."""
    planned: dict[float, list[tuple[float, float]]] = {}
    for distance, yaw, pitch in draw_aim_offsets():
        planned.setdefault(float(distance), []).append((yaw, pitch))
    document = read_aim_range(lines, planned)
    document["planned_distances"] = list(planned)
    return document


def aim_burst_document(lines: Sequence[str], range_lines: Sequence[str] = ()) -> dict[str, object]:
    """``aim_burst.json``: the burst reader's groups, with the single shots of the aim-range run beside them."""
    return read_aim_burst([*lines, *range_lines])


def results(
    lanes: Sequence[Sequence[EngineRun]],
    logs: Mapping[str, Sequence[str]],
    weapons: Mapping[str, str],
    partial: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, object] | None]:
    """``measure.json``, ``aim.json`` and ``aim_range.json`` of the runs' log lines, by run name.

    A run with no log adds nothing, so its values come out missing; ``aim.json`` and ``aim_range.json``
    are None without the log of their run. ``partial`` holds the logs of runs that stopped before their
    last line: their measurement rows go into ``measure.json``, so one stalled step does not lose the
    rows of the steps before it, but they never make ``aim.json`` or ``aim_range.json``.
    """
    order = [run.name for lane in lanes for run in lane]
    every = {**(partial or {}), **logs}
    lines = [line for name in order for line in every.get(name, ())]
    measure = read_measurements(lines, weapons)
    aim = read_aim(logs[AIM_RUN], aim_groups(weapons)) if AIM_RUN in logs else None
    aim_range = aim_range_document(logs[AIM_RANGE_RUN]) if AIM_RANGE_RUN in logs else None
    return measure, aim, aim_range
