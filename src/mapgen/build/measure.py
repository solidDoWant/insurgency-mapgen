"""Reading the ``mapgen_puppet measure`` game-log lines of an engine measurement run.

A puppet in the measurement map (``tests/fixtures/src/build_fixtures.py``, ``fixture_measure``) jumps,
mantles and reloads, and the plugin logs one line per try. This module turns those lines into one JSON
document (``docs/dev/puppet-protocol.md``, "Measurement lines", is the contract):

- ``jump_apex``: the highest rise of the puppet in a plain jump on flat ground, in units.
- ``mantle``: for each input variant, the highest ledge height that a try cleared. A mantle line carries
  the puppet's standing and end positions; the try cleared its ledge when the puppet ended on the floor,
  at most ``LEDGE_SLACK`` units below the ledge's top and with its origin no more than ``HALF_WIDTH``
  short of the ledge's face, which is ``LEDGE_AHEAD`` units east of the station. The plugin stops a try
  by the same rule.
- ``reload``: for each weapon and each kind of reload, the median reload time: from ``+reload`` to the end of
  the reload, the same span for every weapon and kind. A ``tactical`` reload starts with rounds left in the
  magazine; an ``empty`` reload starts after the puppet fired the weapon dry. Each entry also gives
  ``clip_after``, the rounds in the magazine (``m_iClip1``) at the end of the reload, taken only from the
  lines with ``full=1`` (a line without the field counts as ``full=1``); every such try of a weapon and
  kind must give the same value, and it is null when the weapon and kind have none. A ``full=0`` line
  loaded a part-used magazine (the plugin could not fill the magazine inventory): its time counts, its
  clip does not. A closed-bolt weapon can hold one more
  round after a tactical reload than after an empty one, the round in the chamber.
- ``fire``: for each weapon, the median fire cycle, the magazine size (from the weapon's data) and the fire
  ``mode``. The puppet taps the trigger once, then holds it: an ``auto`` weapon keeps firing and its cycle is
  the mean interval between its held shots; a ``semi`` weapon fires no second shot and its cycle is
  ``m_flNextPrimaryAttack`` after the tapped shot less the game time of the tap. Every try of a weapon must
  give the same magazine and mode.
- ``reload_round``: for each weapon that reloads round by round (tube-fed shotguns, the Mosin), the median
  time from one loaded round to the next. A weapon that loads its magazine at once has no entry.
- ``round_by_round``: for each weapon with ``reload_round`` lines, its four numbers together:
  ``first_round_seconds``, the median time from ``+reload`` to the first round of a tactical reload;
  ``round_seconds``, the median time per round after that; ``chamber_seconds``, the extra time of an
  empty reload; and ``interrupt``, the tries that pressed fire after the second loaded round. A reload line
  gives the times from the press to the first round, to the last round and to the end of the reload; the
  time a reload spends on more than its rounds is the first plus the end less the last. The chamber time is
  the median of that time over the empty reloads less the median over the tactical reloads, both only of
  reloads that ended. It is never negative: ``chamber_seconds`` is null and ``chamber_reason`` says why,
  ``missing`` without both medians and ``negative`` when the empty reload spends less time outside its
  rounds than the tactical one (the game then has no separate chamber step to measure);
  ``chamber_reason`` is null when ``chamber_seconds`` has a value. ``interrupt`` gives the tries, how many
  stopped the reload (the shot came before the magazine was full again) and the median seconds from the
  press of fire to the shot; it is null when the weapon has no interrupt line.
- ``fire_control``: the fire-control test, null without its line. ``shots_in_line`` and ``teammate_hits``
  are the shots the puppet fired and the bullet hits it landed on its teammate while the teammate stood
  in the line of fire, summed over the tries; ``fired_when_clear`` is ``yes`` when every try fired once
  the teammate stepped aside, else ``no``. A gate that never fires would also give no blocked shots, so
  the clear phase shows that the teammate is what held the shot. ``in_line_commands`` is the number of
  commands of the blocked phases in which the teammate stood in the line (closer to it than the gate's
  radius), summed over the tries: a teammate that never reached the line also gives no blocked shots.
- ``magazines``: for each weapon with ``magazines`` lines (one per tactical reload, with the round counts
  of each magazine in the inventory before the press and at the end of the reload), the tries, the lowest
  clip at the press, the median seconds from the press to the first tick in a reload and to the end, the
  lists of each try, the rounds of the magazine each try loaded (``loaded_magazines``: the entry of the
  list before that, swapped for the clip at the press, gives the list after; null when none does) and
  ``chambered_round``: ``yes`` when the clip after the reload is above the loaded magazine in every try
  (a round stayed in the chamber), ``no`` when it is in none, ``mixed`` otherwise.
- ``next_magazine``: the rule of ``NEXT_MAGAZINE_RULES`` that explains every tactical reload of every
  weapon, or a null rule and the ``reason``: ``missing`` without lines, ``mixed`` when no rule explains
  them all, ``ambiguous`` when several do (full magazines fit every rule).
- ``slide``: for each input variant, ground (``SLIDE_GROUNDS``) and weapon, the tries and the tries that slid, and
  over the tries that slid the median distance, seconds, start and end speed, eye height and crouched eye
  height, the median speed at each 0.1 s sample, and the stance at the end and the slide state
  (one value, or ``mixed``). ``fires`` and ``aims`` are ``yes``, ``no`` or ``mixed`` over the sliding tries
  that tested them (``-1`` on the line means untested). Values are null when no try slid.
- ``slide_thresholds``: the shortest sprint of a try that slid and the longest of one that did not, from the
  tries with no slide before them; and the same bounds for the gap since the previous slide.
- ``rack``: for each weapon, source (``RACK_SOURCES``: how the puppet got the weapon) and input variant, the
  tries and the medians of ``ready`` (seconds from the draw until the weapon can fire), ``press`` (from the
  draw to the press of fire), ``shot`` (from the press to the shot) and ``first_shot`` (from the draw to the
  shot, ``press`` plus ``shot``), each over the tries that have it (``-1`` on the line means none); null
  without one.
- ``rack_extra``: for each weapon and source with a ``redraw`` row (a weapon that already fired, drawn
  again: the racked baseline) or a failed try, ``draw_seconds``, the ``ready`` of the ``wait`` row less the
  ``ready`` of the ``redraw`` row (a first draw that racks takes longer), and ``fire_seconds``, the
  ``first_shot`` of the ``fire`` row less the ``ready`` and the ``shot`` of the ``redraw`` row (a first press
  of fire that racks shoots later than a racked weapon could), never below 0. Each is null without both
  rows' values.
  ``reason`` is the reason of the first failed try of the weapon and source, null when none failed.
- ``rack_kit``: for each kit and source with a try or a failed try, the tries, the weapons in the kit (every
  try must give the same count; null without a try), the median seconds to rack every weapon of the kit by
  drawing them in turn, and the ``reason`` of the first failed try (null when none failed).

- ``grenade``: for each throwable, throw ``mode`` and planned ``cook`` (the seconds the puppet holds the
  grenade after the pin pull before it lets go), the tries, the tries that ``detonated``, and the medians of
  ``release`` (seconds from the pin pull to the release), ``from_pin`` (from the pin pull to the
  detonation), ``from_release`` (from the release to the detonation) and ``distance`` (units on flat ground
  from the thrower at the release to the detonation), each over the tries that have it; null without one.
- ``grenade_fuse``: for each throwable and mode, ``fuse_seconds`` (the ``from_pin`` of the uncooked row) and
  ``fuse_start``: ``pin`` when the time from the pin is the same for every cook (within ``FUSE_TOLERANCE``)
  and the time from the release is not, ``release`` for the reverse, ``mixed`` when both or neither are the
  same, null without rows of two cooks with both times.
- ``grenade_cancel``: for each throwable and input that tries to put an armed grenade away, the tries,
  ``detonated`` and ``kept`` (``yes``, ``no`` or ``mixed`` over the tries) and the median ``seconds`` until the
  next weapon can fire.
- ``grenade_death``: for each throwable whose holder was killed while it was armed, the tries, ``dropped``
  (a live grenade fell), and the medians of ``offset`` (units from the body to the detonation), ``detonate``
  (seconds from the death to the detonation), ``from_pin`` (from the pin pull to the detonation) and
  ``teammate_damage``, and ``fire`` (a fire started where it landed; null for a grenade without fire).

- ``damage``: for each weapon, ammo type, armour item, planned hit group and distance, the ``tries`` that
  traced the planned group, the ``mismatches`` (bullets that traced another group; reported, not counted)
  and the median health ``lost`` (null without a counted try); see ``mapgen.build.measure_damage``, also for
  the ``damage_shots``, ``damage_walls`` and ``damage_sides`` sections, which a run has only when it logged
  their lines.

- ``door``: for each door (its targetname) and input that the puppet tried at it closed (for example ``near``,
  ``bump`` or ``use``), the door's ``class`` (``DOOR_CLASSES``), the tries, ``opened`` (``yes``, ``no`` or
  ``mixed``), the medians of ``open_seconds`` (from the start of the input until the door stood fully open)
  and ``pass_seconds`` (from the start of the input until the puppet stood past the door), ``closes`` (over
  the tries that opened it: the door closed again by itself in the watch time) and the median
  ``close_seconds`` (from fully open to closed). Each median uses only the tries that have the value.
- ``door_shot``: for each door, the tries in which the puppet shot at a target behind the closed door, the
  ``shots`` and the shots that went ``through`` (hit the target), summed, and ``bullets_pass`` (``yes``,
  ``no`` or ``mixed`` over the tries: at least one shot of the try went through).
- ``breakable``: for each breakable (its targetname) and ``cause`` (``BREAK_CAUSES``), its ``class``
  (``BREAKABLE_CLASSES``), the tries, ``broke`` (``yes``, ``no`` or ``mixed``), ``health`` (the entity's
  health at the start of the tries, ``mixed`` when they differ, null when no try read it) and the median
  ``damage`` it took until it broke, over the tries in which it broke.

- ``pickup``: for each dropped item and the weapon the puppet held, the tries in which the puppet pressed use
  at the item, ``picked`` (``yes``, ``no`` or ``mixed``), ``longest_picked`` and ``shortest_missed`` (the
  longest distance of a try that picked the item up and the shortest of one that did not), and over the
  tries that picked it up: the median ``seconds`` from the press to the item in the inventory, ``swapped``
  (the held weapon dropped in exchange), the inventory ``slot`` and ``gained`` (the items one pickup gave;
  one value or ``mixed``), ``clip_kept`` (the clip after the pickup equals the rounds loaded in the item on
  the ground, over the tries with both) and the median ``reserve`` rounds the pickup added.
- ``pickup_load``: for each picked-up weapon and ``carried`` weapon (the weapon whose magazines the puppet
  carried), the tries and ``loads`` (``yes``, ``no`` or ``mixed``: a reload loaded a carried magazine).
- ``drop_life``: for each dropped item, the tries, ``removed`` (the game removed it within the watch time),
  the median seconds it ``lasted`` over the tries that removed it, and the longest ``watch``.
- ``drop_limit``: for each item, the tries, the items ``dropped`` (every try must give the same count), the
  median items ``remaining`` after the drops and ``capped`` (fewer remained than were dropped).

- ``ladder``: for each ``direction`` (``LADDER_DIRECTIONS``) the puppet climbed a ladder, the tries and the
  medians of ``height`` (units climbed on the ladder), ``seconds`` (the time of that climb), ``speed`` (the
  height over the seconds of each try), ``mount`` (seconds from the start of the move at the ladder until the
  player is on it) and ``dismount`` (seconds from leaving the ladder until the player stands on the floor);
  ``eye_low`` and ``eye_high``, the lowest and highest eye height above the player's origin along every
  climb; and ``fires`` and ``aims`` (``yes``, ``no`` or ``mixed`` over the tries that tested them, ``-1`` on
  the line means untested).
- ``ladder_exit``: for each input that the puppet pressed on a ladder (for example ``jump`` or ``crouch``),
  the tries, ``left`` (the player came off the ladder) and the median of the highest downward ``speed``
  after the input; a speed above the climb speed down shows a slide.
- ``crouch_eye``: the median eye height above the origin of a crouched player, null without a line.
- ``crouch_gap``: for each stance (``STANCES``) held under a low overhang, the tries, ``lowest_passed`` (the
  lowest gap a try passed under) and ``highest_blocked`` (the highest one that blocked it). The hull
  height of the stance is above ``highest_blocked`` and at most ``lowest_passed``.
- ``lean``: for each stance and lean (``left``, ``none`` or ``right``) that the puppet held, whether the
  lean moved the player and the median changes of its eye, shot origin, hull and hitboxes; see
  ``mapgen.build.measure_lean``.
- ``stance_ticks``: for each weapon and stance change (crouch pressed, crouch released, prone pressed from
  standing or crouched, prone pressed again to get up), the game ticks until the eye height stopped changing
  (from the per-tick ``stance_eye`` lines when the log has them); see ``mapgen.build.measure_stance``.
- ``hitgroup``: for each stance and view (``front`` or ``side``) that the puppet scanned, the grid of hit
  groups that rays cast at it met, and the area of each hit group; see ``mapgen.build.measure_hitgroup``.
- ``light``: for each lit area (``dark``, ``medium`` or ``bright``) that the puppet stood in and each bot
  station (``near`` or ``far``), whether a stock bot fired at it and the median seconds to its first shot;
  see ``mapgen.build.measure_light``.
- ``flash``: for each sight, distance and view angle of a flashbang, whether it blinded the puppet and the
  median flash duration and alpha that the game set on it; see ``mapgen.build.measure_light``.
- ``cache``: for each team (``attacker`` or ``defender``), cause of damage (``blast``, ``fire`` or ``bullet``),
  weapon and distance, the median health that a weapon cache lost and whether it was destroyed; see
  ``mapgen.build.measure_cache``.
- ``cache_health``: the median health of a fresh weapon cache, null without a cache line.
- ``pickup_aim``: for each dropped item, kind of try (``aim``, ``edge``, ``past``, ``wall`` or ``second``),
  distance and view offset (yaw, pitch) of an off-aim use press, the angle between the view and the item,
  the tries and which item the puppet picked up; ``pickup_aim_cone``: for each item and distance, the largest
  angle off the item that still picked it up and the smallest that did not; see ``mapgen.build.measure_pickup_aim``.
- ``launcher``: for each launcher weapon, kind of try (``flight``, ``wall`` or ``puppet``) and distance, the
  shots, how each round ended, the bounces, the damage, the launch speed, the drop at the distance, where it
  detonated and how long it flew; ``launcher_spread``: for each launcher weapon and spread try
  (``spread_still`` or ``spread_move``), the angle between the view and the round's launch and its impact;
  see ``mapgen.build.measure_launcher``.
- ``kit_change_at``: for each resupply delay, wait after a resupply and pair of primaries, the tries of a kit
  change, what gave the new weapon (a buy, a resupply or a respawn) and the seconds until the puppet held
  it; see ``mapgen.build.measure_kit_change``.
- ``drop_settle`` and ``drop_settle_cases``: present only when the run logged ``drop_settle`` lines. For each
  dropped or thrown item, surface (flat, or up or down a 30 or 40 degree ramp), speed and try, where the
  item came to rest and how far it travelled; for each item, surface and speed, the median, lowest and
  highest distance over the tries; see ``mapgen.build.measure_drop_settle``.
- ``grenade_bounce``: present only when the run logged ``bounce`` lines. For each thrown item and surface (a
  floor pad of concrete, dirt, wood or metal, the wall, or ``moving`` for a thrower who moves sideways), the
  tick of the first touch, the travel along x, the travel along y up to the first touch,
  the rebound height (pads) or the share of sideways speed the wall leaves (wall), and whether the grenade
  came to rest; see ``mapgen.build.measure_bounce``.
- ``reload_fire``, ``reload_throw``, ``sprint_throw``, ``sprint_reload``, ``sprint_release_throw`` and
  ``underbarrel_reload``: present only when the run logged lines of that kind. Fire or a throw pressed
  partway through a magazine reload (when the shot came, whether the reload finished, and whether a throw was
  refused, waited for the reload or cancelled it), a throw or a reload pressed while sprinting (the speeds and
  times), one throw press after the sprint ends (whether it was taken) and the reload of an underbarrel
  launcher (the times until it is loaded and fires again); see ``mapgen.build.measure_reload_press``.
- ``ammo_dry``, ``ammo_reload``, ``ammo_hold``, ``ammo_spares`` and ``ammo_pickup``: present only when the run logged
  lines of that kind. The rounds of a full gun, the reload of a gun with an empty clip and chamber, a load with
  the trigger held, the reserve a kit gives and the magazines a picked-up gun loads, each with the value of
  every try and the median; see ``mapgen.build.measure_ammo``. Their weapons need not be in the class table.
- ``hit_slow``, ``spawn_protection``, ``bot_damage``, ``bot_damage_values`` and ``bot_damage_victim``: present
  only when the run logged lines of that kind. The speed of a runner after a hit in each hit group, whether a
  bullet hurts a player at set times after its spawn, and the health that a stock bot's bullets take at each
  value of ``bot_damage``; see ``mapgen.build.measure_combat``.
- ``stock_fire``: present only when the run logged lines of that kind. For each light and range, how a stock bot
  fires after it first sees a still player: the time to its first shot, the angle error and the hits in each
  second since sight, and its bursts. ``stock_fire_settings``: the value of each bot setting that the run asked for
  and the value the game then held; see ``mapgen.build.measure_stock_fire``.
- ``movement``: present only when the run logged ``move`` lines. For each weapon, case and phase of the movement
  step, the start, lowest and steady speed, the time and distance to the steady speed, and the times of a
  reversal, a change to prone and a first shot; see ``mapgen.build.measure_movement``.
- ``bot_fire`` and ``bot_fire_settings``: present only when the run logged such lines. For each distance and each
  suppression level at which a stock bot was held, its rounds per second, bursts, share of hits, first shot and
  stances, and the bot settings read back from the game; see ``mapgen.build.measure_bot_fire``. Its weapon need
  not be in the class table.
- ``suppression``: for each weapon, path (``open``, or ``wall`` when the bullet went through a wall first) and
  miss distance of a bullet that passed a target puppet, the median rise of the target's suppression level;
  ``suppression_decay``: the median seconds before the level starts to fall and its fall per second, null
  without a line; ``suppression_spread``: for each weapon and held level, the median and largest angle between
  the aim and the impact of a shot; ``suppression_sway``: for each weapon and held level, the median and largest
  offset of the barrel from the view and its median speed; see ``mapgen.build.measure_suppression``.
- ``magazine_sequence``: for each pattern of shots and reloads that the magazine run played with one weapon
  and one upgrade (null for none), the reloads in order, each with the rounds of every carried magazine
  before and after it (null for a weapon whose ammo uses no magazines), the clip, the chambered round and
  the reload time; see ``mapgen.build.measure_sequence``. Its weapon need not be in the class table.

Throwables are not firearms: their lines and steps name a throwable that the class table need not list. The
explosive tries of a breakable step name ``blast``, the blast damage the plugin deals, which it does not list
either.

A failed try is a ``measure_failed`` line of a rack or rack_kit try that names the try's ``source`` (and,
for a rack try, its ``variant``); the plugin logs it instead of the try's measurement line.
- ``steps``: one entry per ``step`` line, the end of one group of tries that measure one thing: its
  ``name`` (``STEP_NAMES``), its ``weapon`` (null for ``jump``, ``mantle``, ``fire_control`` and ``rack_kit``;
  the throwable for a grenade step), its
  ``status`` (``ok``,
  ``failed`` when a try failed, ``skipped`` when the step does not apply to the weapon), the ``reason`` of
  the first failure or of the skip (null without one), and the ``tries`` it did and the tries that
  ``failed``. The plugin runs each step on its own, so a failed step shows here and does not hide another.

The weapon classnames come from the theater of the round server, so the class of each weapon comes from a
table the operator returns with the values; a weapon that the table does not list is an error. The log is
untrusted input: a malformed measurement line stops the read with ``MeasureError``. Lines that are not
measurement lines are ignored. The output is sorted and has no timestamps, so the same log gives the same
bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mapgen.build.measure_ammo import FIELDS as AMMO_FIELDS
from mapgen.build.measure_ammo import KINDS as AMMO_KINDS
from mapgen.build.measure_ammo import STEPS as AMMO_STEPS
from mapgen.build.measure_ammo import Ammo, AmmoError
from mapgen.build.measure_bot_fire import FIELDS as BOT_FIRE_FIELDS
from mapgen.build.measure_bot_fire import KINDS as BOT_FIRE_KINDS
from mapgen.build.measure_bot_fire import STEP as BOT_FIRE_STEP
from mapgen.build.measure_bot_fire import BotFire, BotFireError
from mapgen.build.measure_bounce import FIELDS as BOUNCE_FIELDS
from mapgen.build.measure_bounce import Bounce, BounceError
from mapgen.build.measure_cache import FIELDS as CACHE_FIELDS
from mapgen.build.measure_cache import KIND as CACHE_KIND
from mapgen.build.measure_cache import Cache, CacheError
from mapgen.build.measure_combat import FIELDS as COMBAT_FIELDS
from mapgen.build.measure_combat import KINDS as COMBAT_KINDS
from mapgen.build.measure_combat import STEPS as COMBAT_STEPS
from mapgen.build.measure_combat import Combat, CombatError
from mapgen.build.measure_damage import FIELDS as DAMAGE_FIELDS
from mapgen.build.measure_damage import (
    SHOT_FIELDS,
    SHOT_KIND,
    SIDE_FIELDS,
    SIDE_KIND,
    WALL_FIELDS,
    WALL_KIND,
    Damage,
    DamageError,
    ShotCounts,
    SideShots,
    WallShots,
)
from mapgen.build.measure_drop_settle import FIELDS as DROP_SETTLE_FIELDS
from mapgen.build.measure_drop_settle import KIND as DROP_SETTLE_KIND
from mapgen.build.measure_drop_settle import DropSettle, DropSettleError
from mapgen.build.measure_hitgroup import FIELDS as HITGROUP_FIELDS
from mapgen.build.measure_hitgroup import HitGroupError, HitGroups
from mapgen.build.measure_kit_change import FIELDS as KIT_CHANGE_FIELDS
from mapgen.build.measure_kit_change import KIND as KIT_CHANGE_KIND
from mapgen.build.measure_kit_change import KitChange, KitChangeError
from mapgen.build.measure_launcher import FIELDS as LAUNCHER_FIELDS
from mapgen.build.measure_launcher import KINDS as LAUNCHER_KINDS
from mapgen.build.measure_launcher import Launcher, LauncherError
from mapgen.build.measure_lean import FIELDS as LEAN_FIELDS
from mapgen.build.measure_lean import TICKS_FIELDS as LEAN_TICKS_FIELDS
from mapgen.build.measure_lean import Lean, LeanError
from mapgen.build.measure_light import DEFAULT_STATION as LIGHT_DEFAULT_STATION
from mapgen.build.measure_light import FIELDS as LIGHT_FIELDS
from mapgen.build.measure_light import KINDS as LIGHT_KINDS
from mapgen.build.measure_light import Light, LightError
from mapgen.build.measure_movement import FIELDS as MOVEMENT_FIELDS
from mapgen.build.measure_movement import KINDS as MOVEMENT_KINDS
from mapgen.build.measure_movement import STEP as MOVEMENT_STEP
from mapgen.build.measure_movement import Movement, MovementError
from mapgen.build.measure_pickup_aim import FIELDS as PICKUP_AIM_FIELDS
from mapgen.build.measure_pickup_aim import KIND as PICKUP_AIM_KIND
from mapgen.build.measure_pickup_aim import PickupAim, PickupAimError
from mapgen.build.measure_reload_press import FIELDS as RELOAD_PRESS_FIELDS
from mapgen.build.measure_reload_press import KINDS as RELOAD_PRESS_KINDS
from mapgen.build.measure_reload_press import ReloadPress, ReloadPressError
from mapgen.build.measure_sequence import FIELDS as SEQUENCE_FIELDS
from mapgen.build.measure_sequence import KIND as SEQUENCE_KIND
from mapgen.build.measure_sequence import SequenceError, Sequences
from mapgen.build.measure_stance import StanceError, StanceTicks
from mapgen.build.measure_stock_fire import FIELDS as STOCK_FIRE_FIELDS
from mapgen.build.measure_stock_fire import KINDS as STOCK_FIRE_KINDS
from mapgen.build.measure_stock_fire import STEP as STOCK_FIRE_STEP
from mapgen.build.measure_stock_fire import StockFire, StockFireError
from mapgen.build.measure_suppression import FIELDS as SUPPRESSION_FIELDS
from mapgen.build.measure_suppression import KINDS as SUPPRESSION_KINDS
from mapgen.build.measure_suppression import Suppression, SuppressionError
from mapgen.stats import median

SCHEMA_VERSION = 44
STEP_NAMES = (
    "jump",
    "mantle",
    "reload_tactical",
    "reload_empty",
    "reload_interrupt",
    "wall",
    "fire_control",
    "slide",
    "rack",
    "rack_kit",
    "grenade",
    "grenade_cancel",
    "grenade_death",
    "door",
    "door_shot",
    "breakable",
    "pickup",
    "pickup_load",
    "drop_life",
    "drop_limit",
    "damage",
    "ladder",
    "ladder_exit",
    "crouch",
    "crouch_gap",
    "lean",
    "hitgroup",
    "light",
    "flash",
    "magazine_sequence",
    "cache",
    "suppression",
    "stance",
    "pickup_aim",
    *RELOAD_PRESS_KINDS,
    "launcher_fire",
    KIT_CHANGE_KIND,
    "drop_settle",
    "grenade_bounce",
    *AMMO_STEPS,
    *COMBAT_STEPS,
    STOCK_FIRE_STEP,
    MOVEMENT_STEP,
    BOT_FIRE_STEP,
    "round_rules",
)
STEP_STATUSES = ("failed", "ok", "skipped")
# The order of the steps in the document: by name, then weapon; the other fields only break ties.
_STEP_ORDER = ("name", "weapon", "status", "reason", "tries", "failed")
RELOAD_KINDS = ("empty", "tactical")
FIRE_MODES = ("auto", "semi")
WEAPON_CLASSES = ("lmg", "rifle", "shotgun", "smg", "sniper")
MAX_LINE = 512
MAX_HEIGHT = 1000.0
MAX_SECONDS = 600.0
MAX_COORD = 32768.0
MAX_CYCLE = 60.0
MAX_MAGAZINE = 1000
# The most magazines a magazines line lists in one inventory; the plugin logs no more than this.
MAX_INVENTORY = 8
NEXT_MAGAZINE_RULES = ("first", "fullest", "last")
# The ledges of fixture_measure: each face is LEDGE_AHEAD units east (+x) of its station. A standing
# origin at most LEDGE_SLACK below the top, and no more than HALF_WIDTH (half a player's hull) short of
# the face, rests on the ledge.
LEDGE_AHEAD = 64.0
LEDGE_SLACK = 2.0
HALF_WIDTH = 16.0
# The ground under a slide try: flat, or the slope of the fixture climbed (up) or descended (down).
SLIDE_GROUNDS = ("down", "flat", "up")
# A slide line samples the speed every 0.1 game seconds from the press of crouch, at most this many
# times; the sprint speed is 288, so a speed has at most three digits.
MAX_SPEED_SAMPLES = 15
MAX_SPEED = 999.0
# Player stances as the game numbers them (m_iCurrentStance): standing, crouched, prone.
STANCES = (0, 1, 2)
# How the puppet got the weapon of a rack try: the plugin's strip and give (as the fire and reload steps
# get theirs), a pickup from the floor, a resupply, or a spawn.
RACK_SOURCES = ("give", "pickup", "resupply", "spawn")
# The inputs that rack_extra compares: draw and wait, press fire at the draw, and draw again a weapon
# that already fired.
RACK_WAIT = "wait"
RACK_FIRE = "fire"
RACK_REDRAW = "redraw"
RACK_VARIANTS = (RACK_WAIT, RACK_FIRE, RACK_REDRAW)
# The most weapons a kit holds.
MAX_KIT = 16
_POSITION = ("start_x", "start_y", "start_z", "end_x", "end_y", "end_z")

_LINE = re.compile(r"mapgen_puppet measure (?P<kind>\S+)(?P<rest>.*)$")
# The line before a lean line that gives how many ticks the lean took (``mapgen.build.measure_lean``).
_LEAN_TICKS = re.compile(r"mapgen_puppet lean_ticks(?P<rest>.*)$")
# The line of one timed stance change (``mapgen.build.measure_stance``).
# The bounce lines have no word "measure": the plugin writes them as ``mapgen_puppet bounce``.
_BOUNCE = re.compile(r"mapgen_puppet bounce(?P<rest>.*)$")
_STANCE_EYE = re.compile(r"mapgen_puppet stance_eye(?P<rest>.*)$")
_STANCE_TICKS = re.compile(r"mapgen_puppet stance_ticks(?P<rest>.*)$")
_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.\-]{1,64})$")
_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
# A failed try: the plugin's ``measure_failed`` line. Its ``kind`` is the plugin's number of the try's kind;
# the reader keeps the failures of the rack (5) and rack_kit (6) tries that name their ``source``.
_FAILED = re.compile(r"mapgen_puppet measure_failed(?P<rest>(?:\s.*)?)$")
_FAILED_PAIR = re.compile(r"^(?P<key>[a-z_]{1,16})=(?P<value>[A-Za-z0-9_.\-]{0,64})$")
RACK_TRY_KIND = "5"
RACK_KIT_TRY_KIND = "6"
# The kit a rack_kit try racks: the plugin names one kit, the kit of the puppet's class.
RACK_KIT = "class"
_FIELDS = {
    "jump_apex": {"map", "uid", "apex"},
    "mantle": {"map", "uid", "variant", "height", "on_ground", *_POSITION},
    "reload": {"map", "uid", "weapon", "kind", "seconds", "clip_after", "full", "first", "last", "end", "ended"},
    "fire": {"map", "uid", "weapon", "magazine", "cycle", "mode", "shots"},
    "reload_round": {"map", "uid", "weapon", "seconds"},
    "interrupt": {"map", "uid", "weapon", "loaded", "stopped", "seconds"},
    "fire_control": {
        "map",
        "uid",
        "teammate",
        "commands",
        "shots_in_line",
        "teammate_hits",
        "clear_shots",
        "in_line",
    },
    "step": {"map", "uid", "name", "weapon", "status", "reason", "tries", "failed"},
    "magazines": {"map", "uid", "weapon", "clip_before", "clip_after", "start", "end", "before", "after"},
    "slide": {
        "map",
        "uid",
        "weapon",
        "variant",
        "ground",
        "sprint",
        "gap",
        "slid",
        "start_speed",
        "end_speed",
        "speeds",
        "seconds",
        "distance",
        "eye",
        "crouch_eye",
        "stance_end",
        "shots",
        "aim",
        "state",
    },
    "rack": {"map", "uid", "weapon", "source", "variant", "ready", "press", "shot"},
    "rack_kit": {"map", "uid", "kit", "source", "weapons", "seconds"},
    "grenade": {"map", "uid", "weapon", "mode", "cook", "release", "detonate", "distance"},
    "grenade_cancel": {"map", "uid", "weapon", "input", "held", "detonated", "kept", "seconds"},
    "grenade_death": {"map", "uid", "weapon", "held", "dropped", "offset", "detonate", "fire", "damage"},
    "door": {"map", "uid", "door", "class", "input", "opened", "open", "pass", "closed", "close"},
    "door_shot": {"map", "uid", "door", "class", "weapon", "shots", "through"},
    "breakable": {"map", "uid", "target", "class", "cause", "weapon", "health", "damage", "broke"},
    "pickup": {
        "map",
        "uid",
        "weapon",
        "held",
        "distance",
        "picked",
        "seconds",
        "swapped",
        "slot",
        "clip",
        "loaded",
        "reserve",
        "gained",
    },
    "pickup_load": {"map", "uid", "weapon", "carried", "loaded"},
    "drop_life": {"map", "uid", "weapon", "lasted", "watch"},
    "drop_limit": {"map", "uid", "weapon", "dropped", "remaining"},
    "ladder": {
        "map",
        "uid",
        "direction",
        "height",
        "seconds",
        "mount",
        "dismount",
        "eye_low",
        "eye_high",
        "shots",
        "aim",
    },
    "ladder_exit": {"map", "uid", "input", "left", "speed"},
    "crouch": {"map", "uid", "eye"},
    "crouch_gap": {"map", "uid", "stance", "gap", "passed"},
    "damage": set(DAMAGE_FIELDS),
    SHOT_KIND: set(SHOT_FIELDS),
    WALL_KIND: set(WALL_FIELDS),
    SIDE_KIND: set(SIDE_FIELDS),
    "lean": set(LEAN_FIELDS),
    "hitgroup": set(HITGROUP_FIELDS),
    SEQUENCE_KIND: set(SEQUENCE_FIELDS),
    **{kind: set(fields) for kind, fields in LIGHT_FIELDS.items()},
    CACHE_KIND: set(CACHE_FIELDS),
    PICKUP_AIM_KIND: set(PICKUP_AIM_FIELDS),
    KIT_CHANGE_KIND: set(KIT_CHANGE_FIELDS),
    DROP_SETTLE_KIND: set(DROP_SETTLE_FIELDS),
    **{kind: set(fields) for kind, fields in SUPPRESSION_FIELDS.items()},
    **{kind: set(fields) for kind, fields in RELOAD_PRESS_FIELDS.items()},
    **{kind: set(fields) for kind, fields in LAUNCHER_FIELDS.items()},
    **{kind: set(fields) for kind, fields in AMMO_FIELDS.items()},
    **{kind: set(fields) for kind, fields in COMBAT_FIELDS.items()},
    **{kind: set(fields) for kind, fields in STOCK_FIRE_FIELDS.items()},
    **{kind: set(fields) for kind, fields in MOVEMENT_FIELDS.items()},
    **{kind: set(fields) for kind, fields in BOT_FIRE_FIELDS.items()},
}
# Fields a line may leave out, with the value that the absence means. A plugin that writes no ``full``
# field only logs reloads that loaded a full magazine.
_DEFAULTS = {"reload": {"full": "1"}, "light": {"station": LIGHT_DEFAULT_STATION}}


class MeasureError(ValueError):
    """A measurement line or the weapon class table is not valid."""


def _number(fields: Mapping[str, str], key: str, upper: float) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise MeasureError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= upper:
        raise MeasureError(f"{key} is out of range: {fields[key]!r}")
    return value


def _coord(fields: Mapping[str, str], key: str) -> float:
    try:
        value = float(fields[key])
    except ValueError as exc:
        raise MeasureError(f"{key} is not a number: {fields[key]!r}") from exc
    if not math.isfinite(value) or abs(value) > MAX_COORD:
        raise MeasureError(f"{key} is out of range: {fields[key]!r}")
    return value


def _positive(fields: Mapping[str, str], key: str, upper: float) -> float:
    value = _number(fields, key, upper)
    if value == 0.0:
        raise MeasureError(f"{key} must be above zero: {fields[key]!r}")
    return value


def _rounds(fields: Mapping[str, str], key: str, lowest: int) -> int:
    text = fields[key]
    if not text.isdigit() or not lowest <= int(text) <= MAX_MAGAZINE:
        raise MeasureError(f"{key} is not a round count from {lowest} to {MAX_MAGAZINE}: {text!r}")
    return int(text)


def _same(table: dict[tuple[str, str], int], key: tuple[str, str], value: int, what: str) -> None:
    if table.setdefault(key, value) != value:
        raise MeasureError(f"weapon {key[0]!r} gave {what} of {table[key]} and {value}")


def _flag(fields: Mapping[str, str], key: str) -> bool:
    if fields[key] not in ("0", "1"):
        raise MeasureError(f"{key} must be 0 or 1: {fields[key]!r}")
    return fields[key] == "1"


def _overhead(fields: Mapping[str, str]) -> float:
    """The seconds a reload spends on more than loading its rounds: the first round plus the end less the last."""
    first, last, end = (_number(fields, key, MAX_SECONDS) for key in ("first", "last", "end"))
    if not first <= last <= end:
        raise MeasureError(f"a reload line needs first <= last <= end, got {first}, {last}, {end}")
    return first + end - last


def _inventory(fields: Mapping[str, str], key: str) -> list[int]:
    """The round counts of a magazine list such as ``30_29_17``; ``none`` is the empty list."""
    text = fields[key]
    if text == "none":
        return []
    parts = text.split("_")
    if len(parts) > MAX_INVENTORY or not all(part.isdigit() and len(part) <= 4 for part in parts):
        raise MeasureError(f"{key} is not a list of at most {MAX_INVENTORY} round counts: {text!r}")
    rounds = [int(part) for part in parts]
    if max(rounds) > MAX_MAGAZINE:
        raise MeasureError(f"{key} has a magazine of more than {MAX_MAGAZINE} rounds: {text!r}")
    return rounds


def loaded_magazines(before: list[int], after: list[int], clip_before: int) -> list[int]:
    """The indices into ``before`` of the magazines that a tactical reload may have loaded.

    The reload takes one magazine out of the inventory and puts the magazine from the gun, with
    ``clip_before`` rounds, back: so an index fits when ``before`` without it, plus ``clip_before``, holds
    the same round counts as ``after``. Several indices fit when they hold the same count.
    """
    wanted = sorted(after)
    return [i for i in range(len(before)) if sorted([*before[:i], *before[i + 1 :], clip_before]) == wanted]


def next_magazine_rules(before: list[int], indices: list[int]) -> set[str]:
    """The rules of ``NEXT_MAGAZINE_RULES`` under which a reload loads one of ``indices`` of ``before``."""
    rules: set[str] = set()
    for i in indices:
        if i == 0:
            rules.add("first")
        if i == len(before) - 1:
            rules.add("last")
        if before[i] == max(before):
            rules.add("fullest")
    return rules


@dataclass(frozen=True)
class _MagazineTry:
    """One ``magazines`` line: a tactical reload with the magazine inventory before and after it."""

    clip_before: int
    clip_after: int
    start: float | None
    end: float
    before: list[int]
    after: list[int]

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _MagazineTry:
        end = _number(fields, "end", MAX_SECONDS)
        start: float | None = _number(fields, "start", MAX_SECONDS) if fields["start"] != "-1" else None
        if start is not None and not 0.0 <= start <= end:
            raise MeasureError(f"start must be -1 or between 0 and end: {fields['start']!r}")
        return cls(
            clip_before=_rounds(fields, "clip_before", 0),
            clip_after=_rounds(fields, "clip_after", 0),
            start=start,
            end=end,
            before=_inventory(fields, "before"),
            after=_inventory(fields, "after"),
        )

    @property
    def indices(self) -> list[int]:
        return loaded_magazines(self.before, self.after, self.clip_before)

    @property
    def loaded(self) -> int | None:
        """The rounds in the magazine that the reload loaded, None when no magazine fits."""
        indices = self.indices
        return self.before[indices[0]] if indices else None


def _magazine_row(weapon: str, weapon_class: str, tries: list[_MagazineTry]) -> dict[str, object]:
    extras = {t.clip_after > t.loaded for t in tries if t.loaded is not None}
    starts = [t.start for t in tries if t.start is not None]
    return {
        "weapon": weapon,
        "class": weapon_class,
        "tries": len(tries),
        "lowest_clip_before": min(t.clip_before for t in tries),
        "start_seconds": round(statistics.median(starts), 4) if starts else None,
        "end_seconds": round(statistics.median(t.end for t in tries), 4),
        "before": [t.before for t in tries],
        "after": [t.after for t in tries],
        "loaded": [t.loaded for t in tries],
        "chambered_round": None if not extras else "mixed" if len(extras) > 1 else "yes" if True in extras else "no",
    }


def _next_magazine(tries: list[_MagazineTry]) -> dict[str, object]:
    """The one rule that explains every tactical reload, or None and why there is none."""
    if not tries:
        return {"rule": None, "reason": "missing", "tries": 0}
    rules = set(NEXT_MAGAZINE_RULES)
    for t in tries:
        rules &= next_magazine_rules(t.before, t.indices)
    if not rules:
        return {"rule": None, "reason": "mixed", "tries": len(tries)}
    if len(rules) > 1:
        return {"rule": None, "reason": "ambiguous", "tries": len(tries)}
    return {"rule": rules.pop(), "reason": None, "tries": len(tries)}


def _speeds(fields: Mapping[str, str]) -> list[float]:
    """The speed samples of a slide line such as ``288_300_250``: whole units per second."""
    parts = fields["speeds"].split("_")
    if len(parts) > MAX_SPEED_SAMPLES or not all(part.isdigit() and len(part) <= 3 for part in parts):
        raise MeasureError(f"speeds is not a list of at most {MAX_SPEED_SAMPLES} speeds: {fields['speeds']!r}")
    return [float(part) for part in parts]


def _optional_count(fields: Mapping[str, str], key: str, upper: int) -> int | None:
    """A count from 0 to ``upper``, or None for ``-1`` (the try did not test it)."""
    text = fields[key]
    if text == "-1":
        return None
    if not text.isdigit() or int(text) > upper:
        raise MeasureError(f"{key} must be -1 or a count from 0 to {upper}: {text!r}")
    return int(text)


@dataclass(frozen=True)
class _SlideTry:
    """One ``slide`` line: a sprint, then a press of crouch, and what the player did after it."""

    sprint: float
    gap: float | None
    slid: bool
    start_speed: float
    end_speed: float
    speeds: list[float]
    seconds: float
    distance: float
    eye: float
    crouch_eye: float
    stance_end: int
    shots: int | None
    aim: int | None
    state: str | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _SlideTry:
        stance = fields["stance_end"]
        if stance not in {str(s) for s in STANCES}:
            raise MeasureError(f"stance_end must be one of {list(STANCES)}: {stance!r}")
        state = _name(fields, "state")
        return cls(
            sprint=_number(fields, "sprint", MAX_SECONDS),
            gap=None if fields["gap"] == "-1" else _number(fields, "gap", MAX_SECONDS),
            slid=_flag(fields, "slid"),
            start_speed=_number(fields, "start_speed", MAX_SPEED),
            end_speed=_number(fields, "end_speed", MAX_SPEED),
            speeds=_speeds(fields),
            seconds=_number(fields, "seconds", MAX_SECONDS),
            distance=_number(fields, "distance", MAX_COORD),
            eye=_number(fields, "eye", MAX_HEIGHT),
            crouch_eye=_number(fields, "crouch_eye", MAX_HEIGHT),
            stance_end=int(stance),
            shots=_optional_count(fields, "shots", MAX_MAGAZINE),
            aim=_optional_count(fields, "aim", 1),
            state=None if state == "none" else state,
        )


def _slide_key(fields: Mapping[str, str], weapon: str) -> tuple[str, str, str]:
    """The variant, ground and weapon of a slide line."""
    ground = fields["ground"]
    if ground not in SLIDE_GROUNDS:
        raise MeasureError(f"ground must be one of {list(SLIDE_GROUNDS)}: {ground!r}")
    return _name(fields, "variant"), ground, weapon


def _one(values: list[object]) -> object:
    """The value every entry has, ``mixed`` when they differ, None without entries."""
    distinct = {repr(v): v for v in values}
    if not distinct:
        return None
    return next(iter(distinct.values())) if len(distinct) == 1 else "mixed"


def _yes_no(values: list[bool]) -> str | None:
    return None if not values else "yes" if all(values) else "no" if not any(values) else "mixed"


def _slide_row(key: tuple[str, str, str], weapon_class: str, tries: list[_SlideTry]) -> dict[str, object]:
    slid = [t for t in tries if t.slid]

    longest = max((len(t.speeds) for t in slid), default=0)
    return {
        "variant": key[0],
        "ground": key[1],
        "weapon": key[2],
        "class": weapon_class,
        "tries": len(tries),
        "slid": len(slid),
        "distance": _median([t.distance for t in slid]),
        "seconds": _median([t.seconds for t in slid]),
        "start_speed": _median([t.start_speed for t in slid]),
        "end_speed": _median([t.end_speed for t in slid]),
        "speeds": [_median([t.speeds[i] for t in slid if i < len(t.speeds)]) for i in range(longest)],
        "eye": _median([t.eye for t in slid]),
        "crouch_eye": _median([t.crouch_eye for t in slid]),
        "stance_end": _one([t.stance_end for t in slid]),
        "fires": _yes_no([t.shots > 0 for t in slid if t.shots is not None]),
        "aims": _yes_no([t.aim == 1 for t in slid if t.aim is not None]),
        "state": _one([t.state for t in slid]),
    }


def _bounds(pairs: list[tuple[float, bool]]) -> dict[str, float | None]:
    """The shortest value of a try that slid and the longest of a try that did not."""
    return {
        "shortest_slid": min((v for v, ok in pairs if ok), default=None),
        "longest_failed": max((v for v, ok in pairs if not ok), default=None),
    }


def _slide_thresholds(tries: list[_SlideTry]) -> dict[str, object]:
    # The sprint bounds come only from tries with no slide before them, so the gap cannot stop the slide;
    # the gap bounds come from the tries that followed a slide.
    return {
        "sprint": _bounds([(t.sprint, t.slid) for t in tries if t.gap is None]),
        "gap": _bounds([(t.gap, t.slid) for t in tries if t.gap is not None]),
    }


def _optional_seconds(fields: Mapping[str, str], key: str) -> float | None:
    """Game seconds, or None for ``-1`` (the try has no such time)."""
    return None if fields[key] == "-1" else _number(fields, key, MAX_SECONDS)


def _source(fields: Mapping[str, str]) -> str:
    source = fields["source"]
    if source not in RACK_SOURCES:
        raise MeasureError(f"source must be one of {list(RACK_SOURCES)}: {source!r}")
    return source


@dataclass(frozen=True)
class _RackTry:
    """One ``rack`` line: a weapon drawn, and the times until it could fire and until it fired."""

    ready: float | None
    press: float | None
    shot: float | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _RackTry:
        press = _optional_seconds(fields, "press")
        shot = _optional_seconds(fields, "shot")
        if shot is not None and press is None:
            raise MeasureError("a rack line with a shot needs the press of fire")
        return cls(ready=_optional_seconds(fields, "ready"), press=press, shot=shot)

    @property
    def first_shot(self) -> float | None:
        return None if self.press is None or self.shot is None else self.press + self.shot


def _median(values: list[float]) -> float | None:
    middle = median(values)
    return None if middle is None else round(middle, 4)


def _rack_row(key: tuple[str, str, str], weapon_class: str, tries: list[_RackTry]) -> dict[str, object]:
    return {
        "weapon": key[0],
        "class": weapon_class,
        "source": key[1],
        "variant": key[2],
        "tries": len(tries),
        "ready": _median([t.ready for t in tries if t.ready is not None]),
        "press": _median([t.press for t in tries if t.press is not None]),
        "shot": _median([t.shot for t in tries if t.shot is not None]),
        "first_shot": _median([t.first_shot for t in tries if t.first_shot is not None]),
    }


def _difference(left: object, *right: object) -> float | None:
    if not isinstance(left, float) or not all(isinstance(r, float) for r in right):
        return None
    return round(left - sum(r for r in right if isinstance(r, float)), 4)


def _not_negative(value: float | None) -> float | None:
    """``value``, or 0 when it is below 0. A held trigger fires in the tick that the weapon can fire, but a
    press at that tick shoots a tick later, so a weapon that needs no rack can seem to shoot early."""
    return None if value is None else max(value, 0.0)


def _rack_extra(
    rows: list[dict[str, object]], failures: Mapping[tuple[str, str], str], classes: Mapping[str, str]
) -> list[dict[str, object]]:
    """For each weapon and source with a redraw row or a failed try, how much longer a first draw and a first
    shot take, and the reason of the first failed try."""
    by_key = {(str(r["weapon"]), str(r["source"]), str(r["variant"])): r for r in rows}
    keys = {(weapon, source) for weapon, source, variant in by_key if variant == RACK_REDRAW} | set(failures)
    out: list[dict[str, object]] = []
    for weapon, source in sorted(keys, key=lambda key: (classes[key[0]], *key)):
        redraw = by_key.get((weapon, source, RACK_REDRAW), {})
        wait = by_key.get((weapon, source, RACK_WAIT), {})
        fire = by_key.get((weapon, source, RACK_FIRE), {})
        out.append(
            {
                "weapon": weapon,
                "class": classes[weapon],
                "source": source,
                "draw_seconds": _difference(wait.get("ready"), redraw.get("ready")),
                "fire_seconds": _not_negative(
                    _difference(fire.get("first_shot"), redraw.get("ready"), redraw.get("shot"))
                ),
                "reason": failures.get((weapon, source)),
            }
        )
    return out


# A throwable is not a firearm, so its lines name it without a weapon class.
GRENADE_STEPS = ("grenade", "grenade_cancel", "grenade_death")
# How far apart two tries' fuse times can be and still count as the same fuse: two server ticks, one for
# the pin pull and one for the release or the detonation, which each land on a tick.
FUSE_TOLERANCE = 2 / 64
MAX_DAMAGE = 10000


@dataclass(frozen=True)
class _GrenadeTry:
    """One ``grenade`` line: a pin pulled, the grenade held for a planned cook, thrown, and its detonation."""

    release: float | None
    detonate: float | None
    distance: float | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _GrenadeTry:
        release = _optional_seconds(fields, "release")
        detonate = _optional_seconds(fields, "detonate")
        distance = None if fields["distance"] == "-1" else _number(fields, "distance", MAX_COORD)
        if distance is not None and detonate is None:
            raise MeasureError("a grenade line with a distance needs the detonation")
        return cls(release=release, detonate=detonate, distance=distance)

    @property
    def from_release(self) -> float | None:
        if self.release is None or self.detonate is None:
            return None
        return self.detonate - self.release


@dataclass(frozen=True)
class _CancelTry:
    """One ``grenade_cancel`` line: a pin pulled, held, then an input that tries to put the grenade away."""

    detonated: bool
    kept: bool
    seconds: float | None


@dataclass(frozen=True)
class _DeathTry:
    """One ``grenade_death`` line: a pin pulled, held, and the holder killed."""

    held: float
    dropped: bool
    offset: float | None
    detonate: float | None
    fire: bool | None
    damage: int | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _DeathTry:
        detonate = _optional_seconds(fields, "detonate")
        offset = None if fields["offset"] == "-1" else _number(fields, "offset", MAX_COORD)
        fire = _optional_count(fields, "fire", 1)
        return cls(
            held=_number(fields, "held", MAX_SECONDS),
            dropped=_flag(fields, "dropped"),
            offset=offset,
            detonate=detonate,
            fire=None if fire is None else fire == 1,
            damage=_optional_count(fields, "damage", MAX_DAMAGE),
        )


def _spread(values: list[float]) -> float:
    return max(values) - min(values)


def _fuse_start(rows: list[dict[str, object]]) -> str | None:
    """Whether the fuse of one throwable and mode runs from the pin pull or from the release.

    A fuse that runs from the pin gives the same time from the pin whatever the cook, and a shorter flight
    after a longer cook; a fuse that runs from the release gives the same flight whatever the cook. It
    needs rows of at least two cooks with both times; ``mixed`` when the times fit neither or both."""
    # One row per cook, so two rows with both times are two cooks.
    timed = [
        (from_pin, from_release)
        for r in rows
        if isinstance(from_pin := r["from_pin"], float) and isinstance(from_release := r["from_release"], float)
    ]
    if len(timed) < 2:
        return None
    pin = _spread([from_pin for from_pin, _ in timed]) <= FUSE_TOLERANCE
    release = _spread([from_release for _, from_release in timed]) <= FUSE_TOLERANCE
    if pin == release:
        return "mixed"
    return "pin" if pin else "release"


@dataclass
class _Grenades:
    """The throwable lines read so far: throws, cancels and deaths, by throwable."""

    throws: dict[tuple[str, str, float], list[_GrenadeTry]] = field(default_factory=dict)
    cancels: dict[tuple[str, str], list[_CancelTry]] = field(default_factory=dict)
    deaths: dict[str, list[_DeathTry]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        weapon = _name(fields, "weapon")
        if kind == "grenade":
            key = (weapon, _name(fields, "mode"), round(_number(fields, "cook", MAX_SECONDS), 4))
            self.throws.setdefault(key, []).append(_GrenadeTry.read(fields))
        elif kind == "grenade_cancel":
            _number(fields, "held", MAX_SECONDS)
            cancel = _CancelTry(
                detonated=_flag(fields, "detonated"),
                kept=_flag(fields, "kept"),
                seconds=_optional_seconds(fields, "seconds"),
            )
            self.cancels.setdefault((weapon, _name(fields, "input")), []).append(cancel)
        else:
            self.deaths.setdefault(weapon, []).append(_DeathTry.read(fields))

    def throw_rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "mode": mode,
                "cook": cook,
                "tries": len(tries),
                "detonated": sum(t.detonate is not None for t in tries),
                "release": _median([t.release for t in tries if t.release is not None]),
                "from_pin": _median([t.detonate for t in tries if t.detonate is not None]),
                "from_release": _median([t.from_release for t in tries if t.from_release is not None]),
                "distance": _median([t.distance for t in tries if t.distance is not None]),
            }
            for (weapon, mode, cook), tries in sorted(self.throws.items())
        ]

    @staticmethod
    def fuse_rows(throws: list[dict[str, object]]) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for weapon, mode in sorted({(str(r["weapon"]), str(r["mode"])) for r in throws}):
            rows = [r for r in throws if r["weapon"] == weapon and r["mode"] == mode]
            uncooked = [r for r in rows if r["cook"] == 0.0]
            out.append(
                {
                    "weapon": weapon,
                    "mode": mode,
                    "fuse_seconds": uncooked[0]["from_pin"] if uncooked else None,
                    "fuse_start": _fuse_start(rows),
                }
            )
        return out

    def cancel_rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "input": cancel_input,
                "tries": len(tries),
                "detonated": _yes_no([t.detonated for t in tries]),
                "kept": _yes_no([t.kept for t in tries]),
                "seconds": _median([t.seconds for t in tries if t.seconds is not None]),
            }
            for (weapon, cancel_input), tries in sorted(self.cancels.items())
        ]

    def death_rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for weapon, tries in sorted(self.deaths.items()):
            timed = [t for t in tries if t.detonate is not None]
            out.append(
                {
                    "weapon": weapon,
                    "tries": len(tries),
                    "dropped": _yes_no([t.dropped for t in tries]),
                    "offset": _median([t.offset for t in tries if t.offset is not None]),
                    "detonate": _median([t.detonate for t in timed if t.detonate is not None]),
                    "from_pin": _median([t.held + t.detonate for t in timed if t.detonate is not None]),
                    "fire": _yes_no([t.fire for t in tries if t.fire is not None]),
                    "teammate_damage": _median([float(t.damage) for t in tries if t.damage is not None]),
                }
            )
        return out


# The doors and breakables of fixture_measure, by entity class. A door's line and a breakable's line name
# the entity (its targetname) and its class; the input or cause that the puppet tried is a name.
DOOR_CLASSES = ("func_door", "func_door_rotating", "prop_door_rotating")
BREAKABLE_CLASSES = ("func_breakable", "func_breakable_surf")
BREAK_CAUSES = ("bullet", "explosive")
OBSTACLE_KINDS = ("door", "door_shot", "breakable")
# The pickup and drop lines name firearms and throwables, so they need no weapon class.
PICKUP_KINDS = ("pickup", "pickup_load", "drop_life", "drop_limit")
# A breakable step can break its target with blast damage, which the weapon class table does not list.
# A damage step fires a weapon for its ammo type, which can be any firearm of a kit.
_UNCLASSED_STEPS = (
    *GRENADE_STEPS,
    "breakable",
    *PICKUP_KINDS,
    "damage",
    SHOT_KIND,
    SEQUENCE_KIND,
    CACHE_KIND,
    "suppression",
    PICKUP_AIM_KIND,
    # A drop_settle step names no weapon of the class table: its lines name a dropped or thrown item.
    DROP_SETTLE_KIND,
    # An ammunition step names the weapons of its own list.
    *AMMO_STEPS,
    # A bot_fire step names the gun of the bot.
    BOT_FIRE_STEP,
    # A grenade_bounce step names a throwable, which the class table of the firearms does not list.
    "grenade_bounce",
    # A movement step names the weapons of its own list.
    MOVEMENT_STEP,
    # The weapon of a sprint_throw step is a throwable.
    "sprint_throw",
    "sprint_release_throw",
    # An underbarrel_reload step names a rifle that the check may have asked for beside its class table.
    "underbarrel_reload",
    # Launchers fire rounds, not bullets: the class table of the firearms does not list them.
    "launcher_fire",
    # A kit_change_at step names the old primary of mapgen_puppet_measure_kit_change_weapons, any primary.
    KIT_CHANGE_KIND,
    # The rifle of the combat rule steps is the plugin's, not one of the check's class table.
    *COMBAT_STEPS,
)
# The weapon slots of a player's inventory, numbered from 0.
MAX_SLOT = 5
# The most items one drop_limit try drops.
MAX_DROPS = 1000


@dataclass(frozen=True)
class _DoorTry:
    """One ``door`` line: an input at a closed door, whether it opened, and whether it closed again."""

    opened: bool
    open: float | None
    passed: float | None
    closed: bool
    close: float | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _DoorTry:
        opened, closed = _flag(fields, "opened"), _flag(fields, "closed")
        open_seconds = _optional_seconds(fields, "open")
        close_seconds = _optional_seconds(fields, "close")
        if open_seconds is not None and not opened:
            raise MeasureError("a door line with an open time needs opened=1")
        if close_seconds is not None and not closed:
            raise MeasureError("a door line with a close time needs closed=1")
        return cls(opened, open_seconds, _optional_seconds(fields, "pass"), closed, close_seconds)


@dataclass(frozen=True)
class _BreakTry:
    """One ``breakable`` line: a breakable shot or blasted until it broke or the try ended."""

    health: int | None
    damage: int
    broke: bool


def _entity_class(fields: Mapping[str, str], allowed: tuple[str, ...], seen: dict[str, str], name: str) -> str:
    """The class of the entity ``name``; every line of one entity must give the same class."""
    entity_class = fields["class"]
    if entity_class not in allowed:
        raise MeasureError(f"class must be one of {list(allowed)}: {entity_class!r}")
    if seen.setdefault(name, entity_class) != entity_class:
        raise MeasureError(f"{name!r} is a {seen[name]} and a {entity_class}")
    return entity_class


@dataclass
class _Obstacles:
    """The door and breakable lines read so far."""

    classes: dict[str, str] = field(default_factory=dict)
    doors: dict[tuple[str, str], list[_DoorTry]] = field(default_factory=dict)
    shots: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    breaks: dict[tuple[str, str], list[_BreakTry]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind == "breakable":
            target = _name(fields, "target")
            _entity_class(fields, BREAKABLE_CLASSES, self.classes, target)
            _name(fields, "weapon")
            cause = fields["cause"]
            if cause not in BREAK_CAUSES:
                raise MeasureError(f"cause must be one of {list(BREAK_CAUSES)}: {cause!r}")
            damage = _optional_count(fields, "damage", MAX_DAMAGE)
            if damage is None:
                raise MeasureError("a breakable line needs the damage")
            tried = _BreakTry(_optional_count(fields, "health", MAX_DAMAGE), damage, _flag(fields, "broke"))
            self.breaks.setdefault((target, cause), []).append(tried)
            return
        door = _name(fields, "door")
        _entity_class(fields, DOOR_CLASSES, self.classes, door)
        if kind == "door":
            self.doors.setdefault((door, _name(fields, "input")), []).append(_DoorTry.read(fields))
            return
        _name(fields, "weapon")
        shots, through = _rounds(fields, "shots", 1), _rounds(fields, "through", 0)
        if through > shots:
            raise MeasureError(f"a door_shot line has {through} shots through of {shots}")
        self.shots.setdefault(door, []).append((shots, through))

    def door_rows(self) -> list[dict[str, object]]:
        return [
            {
                "door": door,
                "class": self.classes[door],
                "input": door_input,
                "tries": len(tries),
                "opened": _yes_no([t.opened for t in tries]),
                "open_seconds": _median([t.open for t in tries if t.open is not None]),
                "pass_seconds": _median([t.passed for t in tries if t.passed is not None]),
                "closes": _yes_no([t.closed for t in tries if t.opened]),
                "close_seconds": _median([t.close for t in tries if t.close is not None]),
            }
            for (door, door_input), tries in sorted(self.doors.items())
        ]

    def shot_rows(self) -> list[dict[str, object]]:
        return [
            {
                "door": door,
                "class": self.classes[door],
                "tries": len(tries),
                "shots": sum(shots for shots, _ in tries),
                "through": sum(through for _, through in tries),
                "bullets_pass": _yes_no([through > 0 for _, through in tries]),
            }
            for door, tries in sorted(self.shots.items())
        ]

    def breakable_rows(self) -> list[dict[str, object]]:
        return [
            {
                "target": target,
                "class": self.classes[target],
                "cause": cause,
                "tries": len(tries),
                "broke": _yes_no([t.broke for t in tries]),
                "health": _one([t.health for t in tries if t.health is not None]),
                "damage": _median([float(t.damage) for t in tries if t.broke]),
            }
            for (target, cause), tries in sorted(self.breaks.items())
        ]


@dataclass(frozen=True)
class _PickupTry:
    """One ``pickup`` line: the puppet pressed use at a dropped item from some distance."""

    distance: float
    picked: bool
    seconds: float | None
    swapped: bool
    slot: int | None
    clip: int | None
    loaded: int | None
    reserve: int | None
    gained: int

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _PickupTry:
        picked = _flag(fields, "picked")
        seconds = _optional_seconds(fields, "seconds")
        swapped = _flag(fields, "swapped")
        slot = _optional_count(fields, "slot", MAX_SLOT)
        clip = _optional_count(fields, "clip", MAX_MAGAZINE)
        reserve = _optional_count(fields, "reserve", MAX_MAGAZINE)
        if picked != (seconds is not None):
            raise MeasureError("a pickup line has a time exactly when picked=1")
        if not picked and (swapped or slot is not None or clip is not None or reserve is not None):
            raise MeasureError("a pickup line with picked=0 has no swap, slot, clip or reserve")
        return cls(
            distance=_number(fields, "distance", MAX_COORD),
            picked=picked,
            seconds=seconds,
            swapped=swapped,
            slot=slot,
            clip=clip,
            loaded=_optional_count(fields, "loaded", MAX_MAGAZINE),
            reserve=reserve,
            gained=_rounds(fields, "gained", 0),
        )


@dataclass
class _Pickups:
    """The pickup and drop lines read so far, by item."""

    pickups: dict[tuple[str, str], list[_PickupTry]] = field(default_factory=dict)
    loads: dict[tuple[str, str], list[bool]] = field(default_factory=dict)
    lives: dict[str, list[tuple[float | None, float]]] = field(default_factory=dict)
    limits: dict[str, list[int]] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        weapon = _name(fields, "weapon")
        if kind == "pickup":
            self.pickups.setdefault((weapon, _name(fields, "held")), []).append(_PickupTry.read(fields))
        elif kind == "pickup_load":
            self.loads.setdefault((weapon, _name(fields, "carried")), []).append(_flag(fields, "loaded"))
        elif kind == "drop_life":
            watch = _positive(fields, "watch", MAX_SECONDS)
            lasted = _optional_seconds(fields, "lasted")
            if lasted is not None and lasted > watch:
                raise MeasureError(f"a drop_life line lasted {lasted} of a {watch} second watch")
            self.lives.setdefault(weapon, []).append((lasted, watch))
        else:
            dropped = _rounds(fields, "dropped", 1)
            if dropped > MAX_DROPS:
                raise MeasureError(f"dropped must be at most {MAX_DROPS}: {dropped}")
            remaining = _rounds(fields, "remaining", 0)
            if remaining > dropped:
                raise MeasureError(f"a drop_limit line has {remaining} items left of {dropped} dropped")
            if self.dropped.setdefault(weapon, dropped) != dropped:
                raise MeasureError(f"{weapon!r} gave {self.dropped[weapon]} and {dropped} dropped items")
            self.limits.setdefault(weapon, []).append(remaining)

    def pickup_rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for (weapon, held), tries in sorted(self.pickups.items()):
            picked = [t for t in tries if t.picked]
            out.append(
                {
                    "weapon": weapon,
                    "held": held,
                    "tries": len(tries),
                    "picked": _yes_no([t.picked for t in tries]),
                    "longest_picked": max((t.distance for t in picked), default=None),
                    "shortest_missed": min((t.distance for t in tries if not t.picked), default=None),
                    "seconds": _median([t.seconds for t in picked if t.seconds is not None]),
                    "swapped": _yes_no([t.swapped for t in picked]),
                    "slot": _one([t.slot for t in picked if t.slot is not None]),
                    "clip_kept": _yes_no(
                        [t.clip == t.loaded for t in picked if t.clip is not None and t.loaded is not None]
                    ),
                    "reserve": _median([float(t.reserve) for t in picked if t.reserve is not None]),
                    "gained": _one([t.gained for t in picked]),
                }
            )
        return out

    def load_rows(self) -> list[dict[str, object]]:
        return [
            {"weapon": weapon, "carried": carried, "tries": len(tries), "loads": _yes_no(tries)}
            for (weapon, carried), tries in sorted(self.loads.items())
        ]

    def life_rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "tries": len(tries),
                "removed": _yes_no([lasted is not None for lasted, _ in tries]),
                "lasted": _median([lasted for lasted, _ in tries if lasted is not None]),
                "watch": max(watch for _, watch in tries),
            }
            for weapon, tries in sorted(self.lives.items())
        ]

    def limit_rows(self) -> list[dict[str, object]]:
        return [
            {
                "weapon": weapon,
                "tries": len(tries),
                "dropped": self.dropped[weapon],
                "remaining": _median([float(r) for r in tries]),
                "capped": _yes_no([r < self.dropped[weapon] for r in tries]),
            }
            for weapon, tries in sorted(self.limits.items())
        ]


# The ladder and crouch lines name no weapon.
CROUCH_KINDS = ("ladder", "ladder_exit", "crouch", "crouch_gap")
# The way a ladder try climbs: from the foot to the top, or from the top to the foot.
LADDER_DIRECTIONS = ("down", "up")


@dataclass(frozen=True)
class _LadderTry:
    """One ``ladder`` line: the puppet mounted a ladder, climbed it one way and stepped off it."""

    height: float
    seconds: float
    mount: float
    dismount: float
    eye_low: float
    eye_high: float
    shots: int | None
    aim: int | None

    @classmethod
    def read(cls, fields: Mapping[str, str]) -> _LadderTry:
        eye_low = _number(fields, "eye_low", MAX_HEIGHT)
        eye_high = _number(fields, "eye_high", MAX_HEIGHT)
        if eye_low > eye_high:
            raise MeasureError(f"a ladder line has eye_low {eye_low} above eye_high {eye_high}")
        return cls(
            height=_positive(fields, "height", MAX_COORD),
            seconds=_positive(fields, "seconds", MAX_SECONDS),
            mount=_number(fields, "mount", MAX_SECONDS),
            dismount=_number(fields, "dismount", MAX_SECONDS),
            eye_low=eye_low,
            eye_high=eye_high,
            shots=_optional_count(fields, "shots", MAX_MAGAZINE),
            aim=_optional_count(fields, "aim", 1),
        )


@dataclass
class _Crouch:
    """The ladder and crouch lines read so far."""

    climbs: dict[str, list[_LadderTry]] = field(default_factory=dict)
    exits: dict[str, list[tuple[bool, float]]] = field(default_factory=dict)
    eyes: list[float] = field(default_factory=list)
    gaps: dict[int, list[tuple[float, bool]]] = field(default_factory=dict)

    def add(self, kind: str, fields: Mapping[str, str]) -> None:
        if kind == "ladder":
            direction = fields["direction"]
            if direction not in LADDER_DIRECTIONS:
                raise MeasureError(f"direction must be one of {list(LADDER_DIRECTIONS)}: {direction!r}")
            self.climbs.setdefault(direction, []).append(_LadderTry.read(fields))
        elif kind == "ladder_exit":
            left = _flag(fields, "left")
            self.exits.setdefault(_name(fields, "input"), []).append((left, _number(fields, "speed", MAX_SPEED)))
        elif kind == "crouch":
            self.eyes.append(_number(fields, "eye", MAX_HEIGHT))
        else:
            stance = fields["stance"]
            if stance not in {str(s) for s in STANCES}:
                raise MeasureError(f"stance must be one of {list(STANCES)}: {stance!r}")
            gap = _positive(fields, "gap", MAX_HEIGHT)
            self.gaps.setdefault(int(stance), []).append((gap, _flag(fields, "passed")))

    def ladder_rows(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for direction, tries in sorted(self.climbs.items()):
            fired = [t.shots > 0 for t in tries if t.shots is not None]
            out.append(
                {
                    "direction": direction,
                    "tries": len(tries),
                    "height": _median([t.height for t in tries]),
                    "seconds": _median([t.seconds for t in tries]),
                    "speed": _median([t.height / t.seconds for t in tries]),
                    "mount": _median([t.mount for t in tries]),
                    "dismount": _median([t.dismount for t in tries]),
                    "eye_low": min(t.eye_low for t in tries),
                    "eye_high": max(t.eye_high for t in tries),
                    "fires": _yes_no(fired),
                    "aims": _yes_no([t.aim == 1 for t in tries if t.aim is not None]),
                }
            )
        return out

    def exit_rows(self) -> list[dict[str, object]]:
        return [
            {
                "input": name,
                "tries": len(tries),
                "left": _yes_no([left for left, _ in tries]),
                "speed": _median([speed for _, speed in tries]),
            }
            for name, tries in sorted(self.exits.items())
        ]

    def eye(self) -> dict[str, object] | None:
        return None if not self.eyes else {"value": _median(self.eyes), "tries": len(self.eyes)}

    def gap_rows(self) -> list[dict[str, object]]:
        return [
            {
                "stance": stance,
                "tries": len(tries),
                "lowest_passed": min((gap for gap, passed in tries if passed), default=None),
                "highest_blocked": max((gap for gap, passed in tries if not passed), default=None),
            }
            for stance, tries in sorted(self.gaps.items())
        ]


def mantle_cleared(height: float, start: tuple[float, float], end: tuple[float, float], on_ground: bool) -> bool:
    """Whether a mantle try that started standing at ``start`` and ended at ``end`` (x, z) stands on its ledge."""
    on_top = end[1] >= start[1] + height - LEDGE_SLACK
    past_face = end[0] >= start[0] + LEDGE_AHEAD - HALF_WIDTH
    return on_ground and on_top and past_face


def _name(fields: Mapping[str, str], key: str) -> str:
    if not _NAME.match(fields[key]):
        raise MeasureError(f"{key} is not a name: {fields[key]!r}")
    return fields[key]


def _pairs(rest: str, kind: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in rest.split():
        pair = _PAIR.match(token)
        if pair is None or pair["key"] in fields:
            raise MeasureError(f"bad field {token!r} in a {kind} line")
        fields[pair["key"]] = pair["value"]
    return fields


def _lean_ticks(text: str) -> tuple[tuple[str, str, str, str], str] | None:
    """The puppet, stance and lean of a ``lean_ticks`` line, and its ticks; None for another line."""
    if len(text) > MAX_LINE:
        raise MeasureError("a log line is too long")
    found = _LEAN_TICKS.search(text)
    if found is None:
        return None
    fields = _pairs(found["rest"], "lean_ticks")
    if set(fields) != LEAN_TICKS_FIELDS:
        raise MeasureError(f"a lean_ticks line needs the fields {sorted(LEAN_TICKS_FIELDS)}, got {sorted(fields)}")
    return (fields["map"], fields["uid"], fields["stance"], fields["lean"]), fields["ticks"]


def _parse_line(text: str) -> tuple[str, dict[str, str]] | None:
    if len(text) > MAX_LINE:
        raise MeasureError("a log line is too long")
    found = _LINE.search(text)
    if found is None:
        return None
    kind = found["kind"]
    if kind not in _FIELDS:
        raise MeasureError(f"unknown measurement kind {kind!r}")
    fields = _pairs(found["rest"], kind)
    for key, value in _DEFAULTS.get(kind, {}).items():
        fields.setdefault(key, value)
    if set(fields) != _FIELDS[kind]:
        raise MeasureError(f"a {kind} line needs the fields {sorted(_FIELDS[kind])}, got {sorted(fields)}")
    return kind, fields


def _rack_failure(text: str) -> tuple[str, dict[str, str]] | None:
    """The kind and fields of a ``measure_failed`` line of a rack or rack_kit try that names its source."""
    found = _FAILED.search(text)
    if found is None:
        return None
    fields: dict[str, str] = {}
    malformed = False
    for token in found["rest"].split():
        pair = _FAILED_PAIR.match(token)
        if pair is None or pair["key"] in fields:
            malformed = True
            continue
        fields[pair["key"]] = pair["value"]
    kind = fields.get("kind")
    if kind not in (RACK_TRY_KIND, RACK_KIT_TRY_KIND) or "source" not in fields:
        return None
    if malformed:
        raise MeasureError(f"bad field in a measure_failed line: {text!r}")
    _source(fields)
    _name(fields, "reason")
    if kind == RACK_TRY_KIND and fields.get("variant") not in RACK_VARIANTS:
        raise MeasureError(f"a rack try's variant must be one of {list(RACK_VARIANTS)}: {fields.get('variant')!r}")
    return kind, fields


def _step(fields: Mapping[str, str], classes: Mapping[str, str]) -> dict[str, object]:
    name, weapon, status, reason = (_name(fields, key) for key in ("name", "weapon", "status", "reason"))
    if name not in STEP_NAMES:
        raise MeasureError(f"unknown step {name!r}")
    if status not in STEP_STATUSES:
        raise MeasureError(f"a step status must be one of {STEP_STATUSES}, got {status!r}")
    if weapon != "none" and weapon not in classes and name not in _UNCLASSED_STEPS:
        raise MeasureError(f"weapon {weapon!r} has no class in the class table")
    tries = _rounds(fields, "tries", 0)
    failed = _rounds(fields, "failed", 0)
    if failed > tries:
        raise MeasureError(f"step {name!r} failed {failed} of {tries} tries")
    return {
        "name": name,
        "weapon": None if weapon == "none" else weapon,
        "status": status,
        "reason": None if reason == "none" else reason,
        "tries": tries,
        "failed": failed,
    }


def check_classes(classes: Mapping[str, str]) -> None:
    for weapon, name in classes.items():
        if name not in WEAPON_CLASSES:
            raise MeasureError(f"weapon {weapon!r} has class {name!r}; the classes are {list(WEAPON_CLASSES)}")


@dataclass
class _Weapons:
    """The weapon lines read so far, keyed by weapon (and by reload kind where the kind matters)."""

    reloads: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    capacities: dict[tuple[str, str], int] = field(default_factory=dict)
    cycles: dict[str, list[float]] = field(default_factory=dict)
    magazines: dict[tuple[str, str], int] = field(default_factory=dict)
    modes: dict[str, str] = field(default_factory=dict)
    rounds: dict[str, list[float]] = field(default_factory=dict)
    firsts: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    overheads: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    interrupts: dict[str, list[tuple[bool, float]]] = field(default_factory=dict)

    def add(self, kind: str, weapon: str, fields: Mapping[str, str]) -> None:
        if kind == "reload":
            reload_kind = fields["kind"]
            if reload_kind not in RELOAD_KINDS:
                raise MeasureError(f"kind must be one of {list(RELOAD_KINDS)}: {reload_kind!r}")
            key = (weapon, reload_kind)
            clip_after = _rounds(fields, "clip_after", 0)
            if _flag(fields, "full"):
                _same(self.capacities, key, clip_after, "clip_after values")
            self.reloads.setdefault(key, []).append(_number(fields, "seconds", MAX_SECONDS))
            self.firsts.setdefault(key, []).append(_number(fields, "first", MAX_SECONDS))
            overhead = _overhead(fields)
            if _flag(fields, "ended"):
                self.overheads.setdefault(key, []).append(overhead)
        elif kind == "interrupt":
            _rounds(fields, "loaded", 0)
            stopped = _flag(fields, "stopped")
            self.interrupts.setdefault(weapon, []).append((stopped, _positive(fields, "seconds", MAX_SECONDS)))
        elif kind == "reload_round":
            self.rounds.setdefault(weapon, []).append(_positive(fields, "seconds", MAX_CYCLE))
        else:
            _same(self.magazines, (weapon, "fire"), _rounds(fields, "magazine", 1), "magazines")
            mode = fields["mode"]
            if mode not in FIRE_MODES:
                raise MeasureError(f"mode must be one of {list(FIRE_MODES)}: {mode!r}")
            if self.modes.setdefault(weapon, mode) != mode:
                raise MeasureError(f"weapon {weapon!r} gave fire modes of {self.modes[weapon]} and {mode}")
            _rounds(fields, "shots", 1)
            self.cycles.setdefault(weapon, []).append(_positive(fields, "cycle", MAX_CYCLE))

    def _median(self, table: Mapping[tuple[str, str], list[float]], key: tuple[str, str]) -> float | None:
        return median(table[key]) if key in table else None

    def chamber(self, weapon: str) -> tuple[float | None, str | None]:
        """The chamber seconds of ``weapon``, or None and the reason it has none."""
        empty = self._median(self.overheads, (weapon, "empty"))
        tactical = self._median(self.overheads, (weapon, "tactical"))
        if empty is None or tactical is None:
            return None, "missing"
        seconds = round(empty - tactical, 4)
        if seconds < 0.0:
            return None, "negative"
        return seconds, None

    def interrupt(self, weapon: str) -> dict[str, object] | None:
        tries = self.interrupts.get(weapon)
        if not tries:
            return None
        return {
            "tries": len(tries),
            "stopped": sum(stopped for stopped, _ in tries),
            "seconds": statistics.median(seconds for _, seconds in tries),
        }

    def round_by_round(self, weapon: str, classes: Mapping[str, str]) -> dict[str, object]:
        chamber, reason = self.chamber(weapon)
        return {
            "weapon": weapon,
            "class": classes[weapon],
            "first_round_seconds": self._median(self.firsts, (weapon, "tactical")),
            "round_seconds": statistics.median(self.rounds[weapon]),
            "chamber_seconds": chamber,
            "chamber_reason": reason,
            "interrupt": self.interrupt(weapon),
        }


@dataclass
class _Kits:
    """The ``rack_kit`` lines read so far, by kit and source."""

    seconds: dict[tuple[str, str], list[float]] = field(default_factory=dict)
    sizes: dict[tuple[str, str], int] = field(default_factory=dict)
    failures: dict[tuple[str, str], str] = field(default_factory=dict)

    def fail(self, fields: Mapping[str, str]) -> None:
        self.failures.setdefault((RACK_KIT, _source(fields)), _name(fields, "reason"))

    def add(self, fields: Mapping[str, str]) -> None:
        key = (_name(fields, "kit"), _source(fields))
        size = _rounds(fields, "weapons", 1)
        if size > MAX_KIT:
            raise MeasureError(f"weapons must be at most {MAX_KIT}: {size}")
        if self.sizes.setdefault(key, size) != size:
            raise MeasureError(f"kit {key[0]!r} gave {self.sizes[key]} and {size} weapons")
        self.seconds.setdefault(key, []).append(_number(fields, "seconds", MAX_SECONDS))

    def rows(self) -> list[dict[str, object]]:
        return [
            {
                "kit": kit,
                "source": source,
                "weapons": self.sizes.get((kit, source)),
                "tries": len(self.seconds.get((kit, source), [])),
                "seconds": _median(self.seconds.get((kit, source), [])),
                "reason": self.failures.get((kit, source)),
            }
            for kit, source in sorted(set(self.seconds) | set(self.failures))
        ]


@dataclass
class _WeaponLines:
    """The lines of one weapon read so far: fire and reloads, magazines, slides and racks."""

    weapons: _Weapons = field(default_factory=_Weapons)
    magazines: dict[str, list[_MagazineTry]] = field(default_factory=dict)
    slides: dict[tuple[str, str, str], list[_SlideTry]] = field(default_factory=dict)
    racks: dict[tuple[str, str, str], list[_RackTry]] = field(default_factory=dict)
    rack_failures: dict[tuple[str, str], str] = field(default_factory=dict)

    def fail_rack(self, fields: Mapping[str, str], classes: Mapping[str, str]) -> None:
        weapon = _name(fields, "weapon")
        if weapon not in classes:
            raise MeasureError(f"weapon {weapon!r} has no class in the class table")
        self.rack_failures.setdefault((weapon, _source(fields)), _name(fields, "reason"))

    def add(self, kind: str, fields: Mapping[str, str], classes: Mapping[str, str]) -> None:
        weapon = _name(fields, "weapon")
        if weapon not in classes:
            raise MeasureError(f"weapon {weapon!r} has no class in the class table")
        if kind == "magazines":
            self.magazines.setdefault(weapon, []).append(_MagazineTry.read(fields))
        elif kind == "slide":
            self.slides.setdefault(_slide_key(fields, weapon), []).append(_SlideTry.read(fields))
        elif kind == "rack":
            key = (weapon, _source(fields), _name(fields, "variant"))
            self.racks.setdefault(key, []).append(_RackTry.read(fields))
        else:
            self.weapons.add(kind, weapon, fields)

    def rack_rows(self, classes: Mapping[str, str]) -> list[dict[str, object]]:
        return [
            _rack_row(key, classes[key[0]], tries)
            for key, tries in sorted(self.racks.items(), key=lambda item: (classes[item[0][0]], *item[0]))
        ]


def _add_damage(damage: Damage | ShotCounts | WallShots | SideShots, fields: Mapping[str, str]) -> None:
    for key in ("weapon", "ammo", "armour"):
        _name(fields, key)
    try:
        damage.add(fields)
    except DamageError as exc:
        raise MeasureError(str(exc)) from exc


def _add_lean(lean: Lean, fields: Mapping[str, str], ticks: dict[tuple[str, str, str, str], str]) -> None:
    key = (fields["map"], fields["uid"], fields["stance"], fields["lean"])
    try:
        lean.add({**fields, "ticks": ticks.pop(key)} if key in ticks else fields)
    except LeanError as exc:
        raise MeasureError(str(exc)) from exc


def _add_hitgroup(groups: HitGroups, fields: Mapping[str, str]) -> None:
    try:
        groups.add(fields)
    except HitGroupError as exc:
        raise MeasureError(str(exc)) from exc


def _add_sequence(sequences: Sequences, fields: Mapping[str, str]) -> None:
    for key in ("weapon", "upgrade"):
        _name(fields, key)
    try:
        sequences.add(fields)
    except SequenceError as exc:
        raise MeasureError(str(exc)) from exc


def _add_cache(cache: Cache, fields: Mapping[str, str]) -> None:
    try:
        cache.add(fields)
    except CacheError as exc:
        raise MeasureError(str(exc)) from exc


def _add_pickup_aim(pickup_aim: PickupAim, fields: Mapping[str, str]) -> None:
    try:
        pickup_aim.add(fields)
    except PickupAimError as exc:
        raise MeasureError(str(exc)) from exc


def _add_launcher(launcher: Launcher, kind: str, fields: Mapping[str, str]) -> None:
    try:
        launcher.add(kind, fields)
    except LauncherError as exc:
        raise MeasureError(str(exc)) from exc


def _add_kit_change(kit_change: KitChange, fields: Mapping[str, str]) -> None:
    try:
        kit_change.add(fields)
    except KitChangeError as exc:
        raise MeasureError(str(exc)) from exc


def _add_drop_settle(drop_settle: DropSettle, fields: Mapping[str, str]) -> None:
    try:
        drop_settle.add(fields)
    except DropSettleError as exc:
        raise MeasureError(str(exc)) from exc


def _add_bounce(bounce: Bounce, fields: Mapping[str, str]) -> None:
    try:
        bounce.add(fields)
    except BounceError as exc:
        raise MeasureError(str(exc)) from exc


def _add_bot_fire(bot_fire: BotFire, kind: str, fields: Mapping[str, str]) -> None:
    try:
        bot_fire.add(kind, fields)
    except BotFireError as exc:
        raise MeasureError(str(exc)) from exc


def _add_ammo(ammo: Ammo, kind: str, fields: Mapping[str, str]) -> None:
    try:
        ammo.add(kind, fields)
    except AmmoError as exc:
        raise MeasureError(str(exc)) from exc


def _add_combat(combat: Combat, kind: str, fields: Mapping[str, str]) -> None:
    try:
        combat.add(kind, fields)
    except CombatError as exc:
        raise MeasureError(str(exc)) from exc


def _add_stock_fire(stock_fire: StockFire, kind: str, fields: Mapping[str, str]) -> None:
    try:
        stock_fire.add(kind, fields)
    except StockFireError as exc:
        raise MeasureError(str(exc)) from exc


def _add_movement(movement: Movement, kind: str, fields: Mapping[str, str]) -> None:
    try:
        movement.add(kind, fields)
    except MovementError as exc:
        raise MeasureError(str(exc)) from exc


def _add_reload_press(reload_press: ReloadPress, kind: str, fields: Mapping[str, str]) -> None:
    try:
        reload_press.add(kind, fields)
    except ReloadPressError as exc:
        raise MeasureError(str(exc)) from exc


def _add_suppression(suppression: Suppression, kind: str, fields: Mapping[str, str]) -> None:
    try:
        suppression.add(kind, fields)
    except SuppressionError as exc:
        raise MeasureError(str(exc)) from exc


def _add_light(light: Light, kind: str, fields: Mapping[str, str]) -> None:
    try:
        light.add(kind, fields)
    except LightError as exc:
        raise MeasureError(str(exc)) from exc


def _read_other_line(
    text: str,
    per_weapon: _WeaponLines,
    kits: _Kits,
    classes: Mapping[str, str],
    lean_ticks: dict[tuple[str, str, str, str], str],
    *,
    stance: StanceTicks,
    bounce: Bounce,
) -> None:
    """Reads a line that is not a measurement line: a lean or stance timing or a failed rack try, else
    nothing."""
    if len(text) > MAX_LINE:
        raise MeasureError("a log line is too long")
    thrown = _BOUNCE.search(text)
    if thrown is not None:
        fields = _pairs(thrown["rest"], "bounce")
        if set(fields) != BOUNCE_FIELDS:
            raise MeasureError(f"a bounce line needs the fields {sorted(BOUNCE_FIELDS)}, got {sorted(fields)}")
        _add_bounce(bounce, fields)
        return
    eye = _STANCE_EYE.search(text)
    if eye is not None:
        fields = _pairs(eye["rest"], "stance_eye")
        try:
            stance.add_eye(fields)
        except StanceError as exc:
            raise MeasureError(str(exc)) from exc
        _name(fields, "map")
        _name(fields, "weapon")
        _number(fields, "uid", 1e10)
        return
    changed = _STANCE_TICKS.search(text)
    if changed is not None:
        fields = _pairs(changed["rest"], "stance_ticks")
        try:
            stance.add(fields)
        except StanceError as exc:
            raise MeasureError(str(exc)) from exc
        _name(fields, "map")
        _name(fields, "weapon")
        _number(fields, "uid", 1e10)
        return
    timed = _lean_ticks(text)
    if timed is not None:
        lean_ticks[timed[0]] = timed[1]
        return
    failure = _rack_failure(text)
    if failure is not None:
        failed_kind, failed_fields = failure
        if failed_kind == RACK_TRY_KIND:
            per_weapon.fail_rack(failed_fields, classes)
        else:
            kits.fail(failed_fields)


def read_measurements(lines: Iterable[str], classes: Mapping[str, str]) -> dict[str, object]:
    """The measurement document of the lines. ``classes`` maps a weapon classname to its weapon class."""
    check_classes(classes)
    maps: set[str] = set()
    apexes: list[float] = []
    mantle: dict[str, list[tuple[float, bool]]] = {}
    per_weapon = _WeaponLines()
    weapons = per_weapon.weapons
    kits = _Kits()
    grenades = _Grenades()
    bounce = Bounce()
    obstacles, pickups, damage, crouch, lean, light, hitgroups, sequences, cache, suppression, drop_settle = (
        _Obstacles(),
        _Pickups(),
        Damage(),
        _Crouch(),
        Lean(),
        Light(),
        HitGroups(),
        Sequences(),
        Cache(),
        Suppression(),
        DropSettle(),
    )
    # The ticks of each lean_ticks line by puppet, stance and lean, until the lean line after it.
    lean_ticks: dict[tuple[str, str, str, str], str] = {}
    stance_ticks, pickup_aim, kit_change, reload_press = StanceTicks(), PickupAim(), KitChange(), ReloadPress()
    launcher, ammo, combat = Launcher(), Ammo(), Combat()
    stock_fire, movement, bot_fire = StockFire(), Movement(), BotFire()
    # The kinds of line that name no firearm.
    by_kind: dict[str, Callable[[str, Mapping[str, str]], None]] = {
        "rack_kit": lambda _, fields: kits.add(fields),
        **dict.fromkeys(GRENADE_STEPS, grenades.add),
        **dict.fromkeys(OBSTACLE_KINDS, obstacles.add),
        **dict.fromkeys(PICKUP_KINDS, pickups.add),
        **dict.fromkeys(CROUCH_KINDS, crouch.add),
        "damage": lambda _, fields: _add_damage(damage, fields),
        SHOT_KIND: lambda _, fields: _add_damage(damage.shots, fields),
        WALL_KIND: lambda _, fields: _add_damage(damage.walls, fields),
        SIDE_KIND: lambda _, fields: _add_damage(damage.sides, fields),
        "lean": lambda _, fields: _add_lean(lean, fields, lean_ticks),
        "hitgroup": lambda _, fields: _add_hitgroup(hitgroups, fields),
        SEQUENCE_KIND: lambda _, fields: _add_sequence(sequences, fields),
        **dict.fromkeys(LIGHT_KINDS, lambda kind, fields: _add_light(light, kind, fields)),
        CACHE_KIND: lambda _, fields: _add_cache(cache, fields),
        PICKUP_AIM_KIND: lambda _, fields: _add_pickup_aim(pickup_aim, fields),
        KIT_CHANGE_KIND: lambda _, fields: _add_kit_change(kit_change, fields),
        DROP_SETTLE_KIND: lambda _, fields: _add_drop_settle(drop_settle, fields),
        **dict.fromkeys(SUPPRESSION_KINDS, lambda kind, fields: _add_suppression(suppression, kind, fields)),
        **dict.fromkeys(AMMO_KINDS, lambda kind, fields: _add_ammo(ammo, kind, fields)),
        **dict.fromkeys(STOCK_FIRE_KINDS, lambda kind, fields: _add_stock_fire(stock_fire, kind, fields)),
        **dict.fromkeys(BOT_FIRE_KINDS, lambda kind, fields: _add_bot_fire(bot_fire, kind, fields)),
        **dict.fromkeys(RELOAD_PRESS_KINDS, lambda kind, fields: _add_reload_press(reload_press, kind, fields)),
        **dict.fromkeys(LAUNCHER_KINDS, lambda kind, fields: _add_launcher(launcher, kind, fields)),
        **dict.fromkeys(COMBAT_KINDS, lambda kind, fields: _add_combat(combat, kind, fields)),
        **dict.fromkeys(MOVEMENT_KINDS, lambda kind, fields: _add_movement(movement, kind, fields)),
    }
    controls: list[tuple[int, int, int, int]] = []
    steps: list[dict[str, object]] = []
    for text in lines:
        parsed = _parse_line(text.rstrip("\n"))
        if parsed is None:
            _read_other_line(
                text.rstrip("\n"), per_weapon, kits, classes, lean_ticks, stance=stance_ticks, bounce=bounce
            )
            continue
        kind, fields = parsed
        maps.add(_name(fields, "map"))
        _number(fields, "uid", 1e10)
        if kind == "jump_apex":
            apexes.append(_number(fields, "apex", MAX_HEIGHT))
        elif kind == "mantle":
            on_ground = _flag(fields, "on_ground")
            height = _number(fields, "height", MAX_HEIGHT)
            x0, _, z0, x1, _, z1 = (_coord(fields, key) for key in _POSITION)
            cleared = mantle_cleared(height, (x0, z0), (x1, z1), on_ground)
            mantle.setdefault(_name(fields, "variant"), []).append((height, cleared))
        elif kind == "fire_control":
            _number(fields, "teammate", 1e10)
            _rounds(fields, "commands", 1)
            blocked, hits, clear, in_line = (
                _rounds(fields, key, 0) for key in ("shots_in_line", "teammate_hits", "clear_shots", "in_line")
            )
            controls.append((blocked, hits, clear, in_line))
        elif kind == "step":
            steps.append(_step(fields, classes))
        elif kind in by_kind:
            by_kind[kind](kind, fields)
        else:
            per_weapon.add(kind, fields, classes)
    if len(maps) > 1:
        raise MeasureError(f"the lines come from several maps: {sorted(maps)}")

    def by_class[T](table: Mapping[str, T]) -> list[tuple[str, T]]:
        return sorted(table.items(), key=lambda item: (classes[item[0]], item[0]))

    magazines, slides = per_weapon.magazines, per_weapon.slides
    rack = per_weapon.rack_rows(classes)
    # A reload-press section is in the document only when the run logged its lines, so a run without
    # those steps gives the document it gave before the steps existed.
    # The drop_settle, ammunition, combat rule, stock_fire, movement and bot_fire sections, too, are there only when
    # the run logged their lines.
    pressed = (
        {kind: reload_press.rows(kind) for kind in reload_press.kinds()}
        | drop_settle.sections()
        | bounce.sections()
        | damage.sections()
        | ammo.sections()
        | combat.sections()
        | stock_fire.sections()
        | movement.sections()
        | bot_fire.sections()
    )
    return pressed | {
        "schema_version": SCHEMA_VERSION,
        "map": next(iter(maps), None),
        "jump_apex": None if not apexes else {"value": max(apexes), "tries": len(apexes)},
        "mantle": [
            {
                "variant": variant,
                "highest_cleared": max((h for h, ok in tries if ok), default=None),
                "tries": len(tries),
            }
            for variant, tries in sorted(mantle.items())
        ],
        "reload": [
            {
                "weapon": weapon,
                "class": classes[weapon],
                "kind": reload_kind,
                "seconds": statistics.median(times),
                "clip_after": weapons.capacities.get((weapon, reload_kind)),
                "tries": len(times),
            }
            for (weapon, reload_kind), times in sorted(
                weapons.reloads.items(), key=lambda item: (classes[item[0][0]], item[0][0], item[0][1])
            )
        ],
        "fire": [
            {
                "weapon": weapon,
                "class": classes[weapon],
                "cycle_seconds": statistics.median(times),
                "magazine": weapons.magazines[(weapon, "fire")],
                "mode": weapons.modes[weapon],
                "tries": len(times),
            }
            for weapon, times in by_class(weapons.cycles)
        ],
        "reload_round": [
            {"weapon": weapon, "class": classes[weapon], "seconds": statistics.median(times), "tries": len(times)}
            for weapon, times in by_class(weapons.rounds)
        ],
        "round_by_round": [weapons.round_by_round(weapon, classes) for weapon, _ in by_class(weapons.rounds)],
        "fire_control": None
        if not controls
        else {
            "tries": len(controls),
            "shots_in_line": sum(c[0] for c in controls),
            "teammate_hits": sum(c[1] for c in controls),
            "fired_when_clear": "yes" if all(c[2] > 0 for c in controls) else "no",
            "in_line_commands": sum(c[3] for c in controls),
        },
        "magazines": [_magazine_row(weapon, classes[weapon], tries) for weapon, tries in by_class(magazines)],
        "next_magazine": _next_magazine([t for _, tries in sorted(magazines.items()) for t in tries]),
        "slide": [
            _slide_row(key, classes[key[2]], tries)
            for key, tries in sorted(
                slides.items(), key=lambda item: (item[0][0], item[0][1], classes[item[0][2]], item[0][2])
            )
        ],
        "slide_thresholds": _slide_thresholds([t for _, tries in sorted(slides.items()) for t in tries]),
        "rack": rack,
        "rack_extra": _rack_extra(rack, per_weapon.rack_failures, classes),
        "rack_kit": kits.rows(),
        "grenade": grenades.throw_rows(),
        "grenade_fuse": _Grenades.fuse_rows(grenades.throw_rows()),
        "grenade_cancel": grenades.cancel_rows(),
        "grenade_death": grenades.death_rows(),
        "damage": damage.rows(),
        "door": obstacles.door_rows(),
        "door_shot": obstacles.shot_rows(),
        "breakable": obstacles.breakable_rows(),
        "pickup": pickups.pickup_rows(),
        "pickup_load": pickups.load_rows(),
        "drop_life": pickups.life_rows(),
        "drop_limit": pickups.limit_rows(),
        "ladder": crouch.ladder_rows(),
        "ladder_exit": crouch.exit_rows(),
        "crouch_eye": crouch.eye(),
        "crouch_gap": crouch.gap_rows(),
        "lean": lean.rows(),
        "stance_ticks": stance_ticks.rows(),
        "hitgroup": hitgroups.rows(),
        "light": light.light_rows(),
        "flash": light.flash_rows(),
        "magazine_sequence": sequences.rows(),
        "cache": cache.rows(),
        "pickup_aim": pickup_aim.rows(),
        "pickup_aim_cone": pickup_aim.cone(),
        "launcher": launcher.rows(),
        "launcher_spread": launcher.spread_rows(),
        "kit_change_at": kit_change.rows(),
        "cache_health": cache.health(),
        "suppression": suppression.rows(),
        "suppression_decay": suppression.decay(),
        "suppression_spread": suppression.spread_rows(),
        "suppression_sway": suppression.sway_rows(),
        "steps": sorted(steps, key=lambda s: tuple("" if s[key] is None else str(s[key]) for key in _STEP_ORDER)),
    }


def to_json(document: Mapping[str, object]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn engine measurement log lines into JSON.")
    parser.add_argument("log", type=Path, help="the game log with the mapgen_puppet measure lines")
    parser.add_argument("classes", type=Path, help='JSON file: {"weapon classname": "rifle|smg|shotgun|sniper|lmg"}')
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        table = json.loads(args.classes.read_text(encoding="utf-8"))
        if not isinstance(table, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in table.items()):
            raise MeasureError("the class table must map names to class names")
        document = read_measurements(args.log.read_text(encoding="utf-8").splitlines(), table)
    except (OSError, ValueError) as exc:
        print(f"measure: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(to_json(document), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
