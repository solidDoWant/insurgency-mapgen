"""Fire cycles, magazines and reloads on the JAX engagement model, one round at a time.

`GunTables` holds the per-agent numbers of `mapgen.sim.guns.Gun` as device arrays; `gun_state` is each
agent's ammunition at the start of a round and `gun_tick` advances it by one tick. The state of one agent:

* ``clip``: the rounds in the gun, the chambered one included;
* ``mags``: the rounds in each carried magazine, in the order the agent carries them. A round-by-round
  weapon keeps its loose rounds in the first slot;
* ``wait``: seconds from the start of the tick until the gun may fire again (the cycle, the end of a
  reload, or an interrupted round-by-round reload);
* ``kind`` and ``reload``: the reload under way (`NONE`, `TACTICAL`, `EMPTY`, or a phase of a round-by-round load:
  `START`, `START_UP`, `ROUNDS`, `TOP_UP`, `FINISH`) and the seconds left until it ends, or until the phase or the
  round under way does;
* ``trigger`` and ``load_stop``: the trigger was held at the last tick, and a fire press has ended the round-by-round
  load under way (the round under way still goes in);
* ``shots`` and ``shot_at``: the rounds fired this tick and the time of the first (-1 with none);
* ``kit`` and ``pending``: the agent's gun, as an index into the batch's gun catalogue (`GunTables`), and the
  gun it has asked for (-1 for none). A pending gun is held until the agent respawns or resupplies, and then
  replaces the old one with a full kit;
* ``estimate`` and ``burst``: the rounds the agent believes are in its gun, and the rounds it fired in
  its current burst. Policies see the estimate, never ``clip`` (`gun_tick`);
* ``racked``: the gun has been drawn since it was given (a spawn or a resupply);
* ``queue``: the rounds left in the burst under way;
* ``fire_mode`` and ``changing``: the fire mode the gun is in (`mapgen.sim.guns.MODES`), and whether its change still
  keeps it from firing;
* ``redraw``: seconds until the gun is drawn again after a ladder.

Fire modes (static read of ``CINSWeaponBallistic``). A gun starts in the highest mode it has (`Gun.start_mode`), and
keeps the mode it is in when it is put away, and in the next life when the same gun is given again. `gun_tick` gets
the mode the agent asks for (``burst`` or ``semi``; neither is the mode the gun starts in). While the gun is in another
mode, the agent presses the fire mode button: each press goes one mode on, in the order of `MODES` and round again. A
press works only when the gun could fire, and then the gun fires nothing for `Gun.mode_change` seconds. In a reload a
press works at once and takes no time. The click of the change is a sound of the player's own view: nobody else
hears it.

Burst fire. A weapon fires bursts when it is in its burst mode.
A trigger pull starts a burst: the first round leaves at once, and the burst fires ``burst_rounds`` rounds a fire
cycle apart, whether or not the trigger stays held. Until the last one the gun cannot be put away or reloaded. Then
the gun waits ``burst_delay`` seconds from the last round
(not a fire cycle: the delay replaces it). A burst ends early when the magazine runs dry.
Semi-automatic fire: one round per press. ``fire`` means "keep firing", and the bot taps the trigger as the gun is
ready again: a gun in burst mode fires burst after burst, and one in semi fires at its cycle too, which is at least the
two ticks of a press and a release (`_PRESS_SECONDS`). This is how the server plays it
(``CINSWeaponBallistic::PrimaryAttack`` at ``0x2ee770`` queues the ``bursts`` rounds after the first, and
``ItemPostFrame`` at ``0x2f0550`` fires them and then waits the burst delay).

Racking. A spawn, a respawn and a resupply
draw the gun unracked, and the draw racks it: the gun fires no sooner than its ``rack`` seconds after that
start. Holding fire does not start the rack sooner or make it shorter. A gun racks once: the end of that draw, or a
switch that breaks it off, marks it racked (static read of ``CINSWeapon::DefaultDeploy``: the first draw clears the
flag, and nothing sets it again on an existing gun). A gun of the secondary slot that is first drawn outside a spawn
zone does not rack.

The fire cycle and the burst delay are whole server ticks (`mapgen.sim.guns.whole_ticks`), except a measured cycle.

The rules. A shooter fires while it has a target, its gun holds rounds, it is not reloading and its cycle
has passed; with a cycle shorter than a tick it fires several rounds in one tick. No reload
starts by itself: a gun that runs dry stays dry until its agent asks for a reload, as the game reloads only when the
player presses the key. A request on a gun that is not full starts a tactical reload when a carried magazine (or a
loose round) can add rounds. A magazine reload takes the magazine the weapon's
choice rule picks (the fullest, or the first with rounds) and puts the old one at the end of the list
with its rounds (a gun with `Gun.drop_partial` loses it); a tactical reload on a closed-bolt
weapon keeps the chambered round. An
empty reload takes the empty time and keeps no round: the gun chambers one round of the new magazine. So a gun
that spawned or reloaded empty holds one round less than its `capacity`, and a request may top it up. A
round-by-round load has three phases. The start (`START`, or `START_UP` with a round in the gun) loads nothing, except
the first round of an empty tube on a gun with `Gun.start_loads`. Then one round goes in per step until the gun is full
or no loose round is left. Full is the capacity when a round was in the chamber at the start (`TOP_UP`) or the start
chambers one (`Gun.start_loads`), and the magazine size on another gun that was empty (`ROUNDS`), because it chambers
one of the loaded rounds at the end. Last comes the end phase (`FINISH`); the gun is ready `Gun.interrupt` seconds after
the last round went in. A shooter with a target and a round in the gun ends the load: the round under way goes in and
the end phase plays. On an empty gun only a new press does, not a trigger held since before the load. A bolt rifle
without `Gun.start_loads` whose load is ended in its start stays empty, and no shot follows (engine check of the m40a1).

Reloads start at the end of a tick and end inside one. A magazine is in before the reload's animation ends: the gun
fires no sooner than its gap after the reload (`Gun.reload_fire_gap`, `Gun.empty_fire_gap`), whether or not the trigger
is held. A reload request counts only when no reload was under way at the start of the tick: one press is one reload.

Where a round goes besides the target (`stray_chances`). Each round flies along the line from the shooter
to its target, in a cone of the gun's spread. Another agent's closeness to that line is 1 on the line and
falls to 0 at the edge of the cone (half-width `BODY_RADIUS` plus the spread's width at the agent's
distance), so a wider spread reaches agents further off the line. Only agents in front of the shooter, no
further than the target and within the gun's cutoff count. A round of a gun with more than one pellet
hits another enemy in sight with `1 - exp(-rate * exposure * closeness)`, the target's kill chance scaled
by the closeness, so one shot can hit several enemies; a single bullet hits only its target.
This is the kill-rate model's rule, which plays no friendly fire. A bullet (`mapgen.sim.jaxbullets`) hits whoever its
line meets, a teammate too.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception
from mapgen.sim.constants import TICK
from mapgen.sim.guns import (
    AUTO,
    BIPOD_TIMES,
    BURST,
    DRAW_SECONDS,
    MODES,
    NOISE_EVENTS,
    NOISE_PHASES,
    SEMI,
    TICK_RATE,
    Gun,
)
from mapgen.sim.settings import LEVEL0_AMMO_NOISE, AmmoNoise

NONE: Final = 0
TACTICAL: Final = 1
EMPTY: Final = 2
ROUNDS: Final = 3
# A round-by-round load that started with a round in the chamber: it ends one round above the magazine size.
TOP_UP: Final = 4
# The start phase of a round-by-round load, of an empty gun and of one with a round in the chamber, and its end phase.
START: Final = 5
START_UP: Final = 6
FINISH: Final = 7
# The second stripper clip of a load of a dry gun (`Gun.clip_next`).
SECOND_CLIP: Final = 8
# A press and a release of the trigger take a server tick each.
_PRESS_SECONDS: Final = 2 / TICK_RATE

# Float32 slack when a time is compared with a tick boundary.
_SLACK: Final = 1e-5
MODE_FEATURES: Final = len(MODES) + 1  # the numbers of `mode_seen`
# Half the width of a player's hull (32 units in the Source engine): a round this close to an agent hits it.
BODY_RADIUS: Final = 16.0
# A reload press with no spare holds the fire for this long (``CINSWeapon::Reload``).
NO_SPARE_SECONDS: Final = 0.5


class GunTables(NamedTuple):
    cycle: Any
    magazine: Any
    chamber: Any
    start_rounds: Any  # the rounds in the gun after a spawn or a resupply
    tactical: Any
    empty: Any
    by_round: Any
    first_round: Any
    per_round: Any
    chamber_time: Any
    interrupt: Any  # from the last round of a load until the gun can fire
    finish: Any  # the end phase of a round-by-round load
    start_loads: Any  # the start phase loads the first round of an empty tube
    next_rule: Any
    start_mags: Any  # A x M
    spread_tan: Any
    spread_pitch: Any  # the pitch share of the spread (`mapgen.sim.guns.Gun.spread_pitch`)
    pellets: Any
    cutoff: Any  # inf without a cutoff
    rack: Any
    rack_in_zone: Any  # the gun racks only when it is first drawn in a spawn zone
    draw: Any  # 0 where not measured
    holster: Any  # the draw time where not measured
    reload_fire_gap: Any  # from the magazine in the gun until it can fire, after a tactical reload
    empty_fire_gap: Any  # and after an empty one
    near_empty: Any  # the tactical reload with at most `low_ammo` rounds in the magazine
    near_fire_gap: Any
    low_ammo: Any
    clip_load: Any  # the loose rounds that a clip puts in (`mapgen.sim.guns.Gun.clip_load`)
    clip_whole: Any
    clip_next: Any
    bipod: Any  # G x the times of `mapgen.sim.guns.BIPOD_TIMES` with the bipod down; all 0 for a gun with no bipod
    drop_partial: Any
    burst_rounds: Any  # rounds of a burst; 0 without a burst mode
    burst_delay: Any
    trigger_delay: Any  # from a press of the trigger until the round leaves; 0 for all but a gun with such a delay
    cocking: Any  # what an uncocked bolt or pump gun takes after its draw; 0 without the step
    start_mode: Any  # the fire mode the gun starts in (`mapgen.sim.guns.Gun.start_mode`)
    mode_change: Any  # the seconds a change of the fire mode takes
    start_lead: Any  # how long before the end of a dry load's start its round is in the gun (`Gun.start_lead`)
    no_interrupt: Any  # a fire press does not stop a round-by-round load
    has_semi: Any  # the weapon has a semi-automatic mode
    next_draw_rate: Any  # what this gun's upgrades divide the draw of the gun taken after it by
    previous_holster_rate: Any  # what they divide the holster of the gun put away for it by
    silenced: Any  # a silencer is on: its shots are heard less far
    shot_db: Any  # the sound level of its shots
    tracer: Any  # G x 2: which of its rounds draw a line (`mapgen.sim.guns.Gun.tracer`)
    flashlight: Any  # a weapon light is fitted
    laser: Any  # a laser sight is fitted
    length: Any  # what its upgrades add to the reach that a near wall blocks
    # G x 2: each gun's melee reach and damage (0 for a firearm); None without a melee gun, so a batch of
    # firearms compiles the bullet path only.
    melee: Any = None
    # G x 3: what `takes_spares` compares of two guns: the ammunition type (0: none), whether it loads round by round,
    # and the magazine. A table of every pair would not fit the catalogue of chosen kits.
    fits: Any = None
    # G x P x E x 2: for each of the P `mapgen.sim.guns.NOISE_PHASES` the sounds that others hear (share of the phase's
    # length, share of a step's gain; 0 gain for none), G: the dry click and G: the melee hit. None where no gun of the
    # catalogue has any.
    noise: Any = None
    dry_noise: Any = None
    hit_noise: Any = None


def _noise_tables(guns: Sequence[Gun]) -> dict[str, Any]:
    if not any(g.noises or g.dry_noise or g.hit_noise for g in guns):
        return {}
    table = np.zeros((len(guns), len(NOISE_PHASES), NOISE_EVENTS, 2), np.float32)
    for row, gun in enumerate(guns):
        used = [0] * len(NOISE_PHASES)
        for phase, share, loud in gun.noises:
            table[row, phase, used[phase]] = share, loud
            used[phase] += 1
    return {
        "noise": jnp.asarray(table),
        "dry_noise": jnp.asarray([g.dry_noise for g in guns], jnp.float32),
        "hit_noise": jnp.asarray([g.hit_noise for g in guns], jnp.float32),
    }


def gun_tables(guns: Sequence[Gun]) -> GunTables:
    """Device tables for one gun per row, for a catalogue of guns or one gun per agent; raises ValueError for a
    gun with a value not measured yet."""
    for gun in guns:
        missing = gun.missing()
        if missing:
            raise ValueError(f"a gun has no value for {', '.join(missing)}")
    slots = max([1] + [int(g.spares or 0) for g in guns if not g.round_by_round])
    mags = np.zeros((len(guns), slots), dtype=np.int32)
    for a, g in enumerate(guns):
        if g.round_by_round:
            mags[a, 0] = int(g.spares or 0)
        else:
            mags[a, : int(g.spares or 0)] = int(g.magazine or 0)

    def floats(name: str) -> Any:
        return jnp.asarray([float(getattr(g, name) or 0.0) for g in guns], jnp.float32)

    return GunTables(
        cycle=floats("played_cycle"),
        magazine=jnp.asarray([int(g.magazine or 0) for g in guns], jnp.int32),
        chamber=jnp.asarray([bool(g.chamber) for g in guns]),
        start_rounds=jnp.asarray([g.start_rounds for g in guns], jnp.int32),
        tactical=floats("tactical"),
        empty=floats("empty"),
        by_round=jnp.asarray([g.round_by_round for g in guns]),
        first_round=floats("first_round"),
        per_round=floats("per_round"),
        chamber_time=floats("chamber_time"),
        interrupt=floats("interrupt"),
        finish=floats("finish"),
        start_loads=jnp.asarray([g.start_loads for g in guns]),
        next_rule=jnp.asarray([g.choice == "next" for g in guns]),
        start_mags=jnp.asarray(mags),
        spread_tan=jnp.asarray([np.tan(g.spread) for g in guns], jnp.float32),
        spread_pitch=floats("spread_pitch"),
        pellets=jnp.asarray([g.pellets for g in guns], jnp.float32),
        cutoff=jnp.asarray([np.inf if g.cutoff is None else g.cutoff for g in guns], jnp.float32),
        # A melee weapon has no round to rack: its first draw takes as long as any other.
        rack=jnp.asarray([float((g.draw if g.melee_range is not None else g.rack) or 0.0) for g in guns], jnp.float32),
        rack_in_zone=jnp.asarray([g.rack_in_zone for g in guns]),
        draw=floats("draw"),
        holster=jnp.asarray([float((g.draw if g.holster is None else g.holster) or 0.0) for g in guns], jnp.float32),
        reload_fire_gap=floats("reload_fire_gap"),
        empty_fire_gap=floats("empty_fire_gap"),
        near_empty=jnp.asarray([float(g.near_empty or g.tactical or 0.0) for g in guns], jnp.float32),
        near_fire_gap=jnp.asarray([float(g.near_fire_gap or g.reload_fire_gap or 0.0) for g in guns], jnp.float32),
        low_ammo=jnp.asarray([g.low_ammo for g in guns], jnp.int32),
        clip_load=jnp.asarray([g.clip_load for g in guns], jnp.int32),
        clip_whole=jnp.asarray([g.clip_whole for g in guns]),
        clip_next=floats("clip_next"),
        bipod=jnp.asarray([g.bipod_times or (0.0,) * len(BIPOD_TIMES) for g in guns], jnp.float32),
        drop_partial=jnp.asarray([g.drop_partial for g in guns]),
        burst_rounds=jnp.asarray([g.burst_rounds for g in guns], jnp.int32),
        burst_delay=floats("played_burst_delay"),
        trigger_delay=floats("played_trigger_delay"),
        cocking=floats("cocking"),
        start_mode=jnp.asarray([g.start_mode for g in guns], jnp.int32),
        mode_change=floats("played_mode_change"),
        start_lead=floats("start_lead"),
        no_interrupt=jnp.asarray([g.no_interrupt for g in guns]),
        has_semi=jnp.asarray([g.has_semi for g in guns]),
        next_draw_rate=floats("next_draw_rate"),
        previous_holster_rate=floats("previous_holster_rate"),
        fits=jnp.asarray([(_ammo_id(g.ammo), g.round_by_round, g.magazine or 0) for g in guns], jnp.int32),
        silenced=jnp.asarray([g.silenced for g in guns]),
        shot_db=jnp.asarray([fireperception.shot_level(g.silenced, g.shot_db) for g in guns], jnp.float32),
        tracer=jnp.asarray([g.tracer for g in guns], jnp.int32),
        flashlight=jnp.asarray([g.flashlight for g in guns]),
        laser=jnp.asarray([g.laser for g in guns]),
        length=floats("length"),
        melee=jnp.asarray(
            [(g.melee_range or 0.0, g.melee_damage or 0.0, g.melee_behind or 0.0) for g in guns], jnp.float32
        )
        if any(g.melee_range is not None for g in guns)
        else None,
        **_noise_tables(guns),
    )


def _ammo_id(name: str) -> int:
    """An ammunition type as a number that no other type of a theater has; 0 for none."""
    return 0 if not name else zlib.crc32(name.encode()) & 0x7FFFFFFF


def takes_spares(fits: Any, gun: Any, other: Any) -> Any:
    """`mapgen.sim.guns.takes_magazines_of` for the catalogue rows `gun` and `other`; `fits` is `GunTables.fits`."""
    one, two = fits[gun], fits[other]
    ammo, by_round, magazine = one[..., 0], one[..., 1], one[..., 2]
    same = (ammo != 0) & (ammo == two[..., 0]) & (by_round == two[..., 1])
    return same & ((by_round == 1) | (two[..., 2] <= magazine))


def put_guns(catalogue: GunTables, guns: Sequence[Gun], rows: Sequence[int]) -> GunTables:
    """`catalogue`, the tables of `guns`, after the guns of `rows` changed. It gives what `gun_tables` makes
    of all of `guns`, without going over the guns that stayed. The changed guns carry no more magazines than the tables
    have room for."""
    at = np.asarray(rows, np.int64)
    changed = [guns[int(i)] for i in at]
    new = gun_tables(changed)
    room = catalogue.start_mags.shape[1]
    if new.start_mags.shape[1] > room:
        raise ValueError(f"a gun has {new.start_mags.shape[1]} magazines, and the tables have room for {room}")
    out: dict[str, Any] = {}
    for name, old, value in zip(GunTables._fields, catalogue, new, strict=True):
        if old is None and value is None:
            out[name] = None
            continue
        # Only a catalogue with a knife has a table for it.
        kept = np.zeros((len(guns), *value.shape[1:]), value.dtype) if old is None else np.array(old)
        if name == "start_mags":
            kept[at] = 0
            kept[at, : value.shape[1]] = np.asarray(value)
        else:
            kept[at] = 0 if value is None else np.asarray(value)
        out[name] = jnp.asarray(kept)
    return GunTables(**out)


def agent_tables(catalogue: GunTables, kit: Any, deploy: Any = None, no_rack: Any = None) -> GunTables:
    """The tables of each agent's gun: the rows of `catalogue` its index in `kit` picks. `deploy` is how many times as
    fast each agent draws and readies a gun (`GunTables.draw` and `rack`, not `holster`); None: as the catalogue.
    `no_rack`: the agents that ready a new gun in its plain draw time, the game's own bots (static read of
    ``CINSWeapon::GetDeployActivity``, which gives an owner with ``IsBot`` the draw without the rack)."""
    out = GunTables(*(None if field is None else field[kit] for field in catalogue))
    if no_rack is not None:
        out = out._replace(rack=jnp.where(no_rack, jnp.where(out.draw > 0, out.draw, DRAW_SECONDS), out.rack))
    if deploy is None:
        return out
    return out._replace(draw=out.draw / deploy, rack=out.rack / deploy)


def capacity(t: GunTables) -> Any:
    """The most rounds each gun of `t` can hold: its magazine, and the round in the chamber of a closed-bolt gun."""
    return t.magazine + t.chamber


def cone_closeness(positions: Any, target: Any, reach: Any, spread_tan: Any) -> Any:
    """A x A: how close agent j stands to the line from shooter s to its target `target[s]`, from 1 on the
    line to 0 at the edge of the cone; 0 behind the shooter, beyond `reach[s]` units along the line, for
    the shooter itself and for its target."""
    delta = positions[None, :, :] - positions[:, None, :]
    aim = jnp.take_along_axis(delta, target[:, None, None], axis=1)[:, 0, :]
    length = jnp.sqrt((aim**2).sum(axis=1))
    unit = aim / jnp.maximum(length, 1e-6)[:, None]
    along = (delta * unit[:, None, :]).sum(axis=2)
    off = jnp.sqrt(jnp.maximum((delta**2).sum(axis=2) - along**2, 0.0))
    width = BODY_RADIUS + jnp.maximum(along, 0.0) * spread_tan[:, None]
    count = positions.shape[0]
    others = ~jnp.eye(count, dtype=bool) & (jnp.arange(count)[None, :] != target[:, None])
    inside = others & (along > 0) & (along <= reach[:, None]) & (length[:, None] > 0)
    return jnp.where(inside, jnp.clip(1 - off / width, 0.0, 1.0), 0.0)


def stray_chances(t: GunTables, *, closeness: Any, rate: Any, exposure: Any, enemy: Any) -> Any:
    """A x A: the chance that shooter s's rounds this tick hit an enemy j besides its target (`enemy[s, j]`: an enemy
    in s's sight). `rate[s, j]` is s's kill rate on j and `exposure[s]` the seconds of fire of its target's kill
    chance. Only the kill-rate model has this rule: a bullet has its own line (`mapgen.sim.jaxbullets`)."""
    spray = (t.pellets > 1)[:, None] & enemy
    return jnp.where(spray, 1 - jnp.exp(-rate * exposure[:, None] * closeness), 0.0)


def gun_state(guns: Sequence[Gun], tables: GunTables, rounds: int) -> dict[str, np.ndarray[Any, Any]]:
    """Every agent's ammunition at the start of each of `rounds` rounds: a full gun and its spares. `tables`
    is the catalogue whose first rows are the agents' `guns`, in order. Every gun starts unracked and waits its rack
    time, as after a spawn."""
    count = len(guns)
    # Read on the host: a row of each table on the device would compile a program for each of their shapes.
    rounds_in, mags, rack, mode = (
        np.asarray(table)[:count] for table in (tables.start_rounds, tables.start_mags, tables.rack, tables.start_mode)
    )
    return {
        "queue": np.zeros((rounds, count), np.int32),
        "clip": np.tile(rounds_in, (rounds, 1)),
        "mags": np.tile(mags, (rounds, 1, 1)),
        "wait": np.tile(rack.astype(np.float32), (rounds, 1)),
        "kind": np.zeros((rounds, count), np.int32),
        "reload": np.zeros((rounds, count), np.float32),
        "shots": np.zeros((rounds, count), np.int32),
        "shot_at": np.full((rounds, count), -1.0, np.float32),
        "estimate": np.tile(rounds_in.astype(np.float32), (rounds, 1)),
        "burst": np.zeros((rounds, count), np.int32),
        "kit": np.tile(np.arange(count, dtype=np.int32), (rounds, 1)),
        "pending": np.full((rounds, count), -1, np.int32),
        "racked": np.zeros((rounds, count), bool),
        "trigger": np.zeros((rounds, count), bool),
        "load_stop": np.zeros((rounds, count), bool),
        "fire_mode": np.tile(mode, (rounds, 1)),
        "changing": np.zeros((rounds, count), bool),
        "swing": np.zeros((rounds, count), np.float32),
        "redraw": np.zeros((rounds, count), np.float32),
        "uncocked": np.zeros((rounds, count), bool),
        "aim_held": np.zeros((rounds, count), bool),
    }


# Seconds from the start of a swing to its hit test. The game sweeps the swing's box from one side to the other between
# the `StartTime` and the `EndTime` of the theater's swing (0.1 and 0.34 s for each melee weapon), so it meets a target
# straight ahead half way between them.
SWING_LANDS: Final = 0.22


def swing_lands(g: dict[str, Any]) -> Any:
    """Whose swing, made in an earlier tick, meets its target in the coming one."""
    return (g["swing"] > 0.0) & (g["swing"] <= TICK + _SLACK)


def switch_seconds(out: GunTables, new: GunTables, *, racked: Any, in_zone: Any = False) -> Any:
    """Seconds from a weapon switch until the new gun can fire: the holster time of the gun put away plus the draw
    time of the gun taken. A gun with no measured holster holsters for its own draw time.
    A gun not yet racked takes its rack time as the draw; one that racks only in a spawn zone does so where `in_zone`.
    The upgrades of each gun (a sling) also divide the other gun's part."""
    draw = jnp.where(~racked & (~new.rack_in_zone | in_zone), new.rack, new.draw)
    return out.holster / new.previous_holster_rate + draw / out.next_draw_rate


def gun_list(catalogue: GunTables, rows: Any) -> dict[str, Any]:
    """The list of the guns that each agent carries (`rows`: ... x G catalogue rows, -1 for an empty place), every gun
    full, and the gun in hand: the first one of the list. The kit gives the order: the slots in the engine's order, so
    a kit with no primary starts with its first secondary in hand.

    ``list_kit`` holds the row of each gun, also of the one in hand. The other ``list_`` fields are the ammunition of
    the guns that are put away; those of the gun in hand are ``clip``, ``mags``, ``estimate``, ``racked``,
    ``fire_mode`` and ``uncocked``, and its place is ``hand``."""
    rows = jnp.asarray(rows, jnp.int32)
    t = agent_tables(catalogue, jnp.maximum(rows, 0))
    return {
        "list_kit": rows,
        "list_clip": t.start_rounds,
        "list_mags": t.start_mags,
        "list_estimate": t.start_rounds.astype(jnp.float32),
        "list_racked": jnp.zeros(rows.shape, bool),
        "list_fire_mode": t.start_mode,
        "list_uncocked": jnp.zeros(rows.shape, bool),
        "hand": jnp.argmax(rows >= 0, axis=-1).astype(jnp.int32),
    }


def deal_guns(catalogue: GunTables, g: dict[str, Any], fresh: Any, rows: Any) -> dict[str, Any]:
    """Gives the agents in `fresh` (a respawn or a resupply) the guns `rows` (A x G), every gun full, with the first one
    in hand. `gun_tick` fills the gun in hand. A gun that the agent had in the same place keeps its fire mode, as the
    game remembers a player's choice for each weapon."""
    new = gun_list(catalogue, rows)
    old = put_away(g, fresh)
    new["list_fire_mode"] = jnp.where(new["list_kit"] == g["list_kit"], old["list_fire_mode"], new["list_fire_mode"])

    def pick(name: str) -> Any:
        return jnp.where(fresh.reshape(-1, *(1,) * (g[name].ndim - 1)), new[name], g[name])

    first = jnp.take_along_axis(new["list_kit"], new["hand"][:, None], axis=1)[:, 0]
    mode = jnp.take_along_axis(new["list_fire_mode"], new["hand"][:, None], axis=1)[:, 0]
    return {
        **g,
        **{name: pick(name) for name in new},
        "kit": jnp.where(fresh, jnp.maximum(first, 0), g["kit"]),
        "fire_mode": jnp.where(fresh, mode, g["fire_mode"]),
        "pending": jnp.where(fresh, -1, g["pending"]),
    }


def next_gun(g: dict[str, Any]) -> Any:
    """The place of the gun after the one in hand (A), round the list; the gun in hand when there is no other."""
    count = g["list_kit"].shape[1]
    places = (g["hand"][:, None] + 1 + jnp.arange(count)[None, :]) % count
    there = jnp.take_along_axis(g["list_kit"], places, axis=1) >= 0
    return jnp.take_along_axis(places, jnp.argmax(there, axis=1)[:, None], axis=1)[:, 0].astype(jnp.int32)


def best_gun(catalogue: GunTables, g: dict[str, Any]) -> Any:
    """The place of the gun (A) that a bot of the server takes in a fight (`CINSNextBot::ChooseBestWeapon`): the first
    one of its list that has a round, in the gun or in a magazine, and its knife when none has. An agent with neither
    keeps what it holds."""
    held = put_away(g, jnp.ones(g["hand"].shape, bool))
    rows = held["list_kit"]
    swings = jnp.zeros(rows.shape, bool) if catalogue.melee is None else catalogue.melee[jnp.maximum(rows, 0), 0] > 0
    loaded = (rows >= 0) & (swings | (held["list_clip"] > 0) | (held["list_mags"] > 0).any(axis=-1))
    return jnp.where(loaded.any(axis=1), jnp.argmax(loaded, axis=1), g["hand"]).astype(jnp.int32)


def _at(values: Any, place: Any) -> Any:
    """The entry `place` (A) of each agent's list `values` (A x G x ...)."""
    return jax.vmap(lambda row, k: row[k])(values, place)


def _put(values: Any, place: Any, new: Any, who: Any) -> Any:
    """`values` (A x G x ...) with `new` (A x ...) at the entry `place` of the agents in `who`."""
    return jax.vmap(lambda row, k, v, on: row.at[k].set(jnp.where(on, v, row[k])))(values, place, new, who)


STOWED: Final = ("clip", "mags", "estimate", "racked", "fire_mode", "uncocked")


def put_away(g: dict[str, Any], who: Any) -> dict[str, Any]:
    """The gun state with the gun in hand of the agents in `who` written back to its place in the list.
    A gun put away has had its first draw, so it racks no more."""
    held = {**g, "racked": g["racked"] | who} if "racked" in g else g
    return {**g, **{f"list_{n}": _put(g[f"list_{n}"], g["hand"], held[n], who) for n in STOWED if n in g}}


def rounds_carried(g: dict[str, Any]) -> Any:
    """The rounds in every gun and every spare magazine of each agent."""
    if "list_kit" not in g:
        return g["clip"] + g["mags"].sum(axis=-1)
    away = put_away(g, jnp.ones(g["kit"].shape, bool))
    return ((away["list_clip"] + away["list_mags"].sum(axis=-1)) * (away["list_kit"] >= 0)).sum(axis=-1)


def kit_used(catalogue: GunTables, g: dict[str, Any], rows: Any) -> Any:
    """Which agents miss what a resupply gives their guns: as many rounds as a magazine of the gun in hand or more, of
    those in the full guns of their kit (`rows`: A x G catalogue rows, -1 for none), or the gun of a kit change that
    waits."""
    t = agent_tables(catalogue, jnp.maximum(rows, 0))
    full = ((t.start_rounds + t.start_mags.sum(axis=-1)) * (rows >= 0)).sum(axis=-1)
    return (rounds_carried(g) + agent_tables(catalogue, g["kit"]).magazine <= full) | (g["pending"] >= 0)


def switch_guns(catalogue: GunTables, g: dict[str, Any], to: Any, *, in_zone: Any = False) -> dict[str, Any]:
    """Each agent puts its gun away and takes the one at place `to` (A) of its list; -1, an empty place and the gun in
    hand change nothing, and neither does a switch while rounds of a burst are still to fire. The ammunition of
    each gun stays with it, a reload under way stops (the magazines are
    untouched until a reload ends), and the new gun waits `switch_seconds` before it fires. The gun put away has had its
    first draw, so it racks no more. `in_zone`: the agent stands in its spawn zone."""
    place = jnp.maximum(to, 0)
    row = _at(g["list_kit"], place)
    request = (to >= 0) & (row >= 0) & (place != g["hand"]) & (g["queue"] <= 0)
    new = {name: _at(g[f"list_{name}"], place) for name in STOWED}
    out = agent_tables(catalogue, g["kit"])
    taken = agent_tables(catalogue, jnp.maximum(row, 0), g.get("deploy"), g.get("no_rack"))
    seconds = switch_seconds(out, taken, racked=new["racked"], in_zone=in_zone)
    seconds = seconds + jnp.where(new["uncocked"], taken.cocking, 0.0)
    pick = request[:, None]
    return {
        **put_away(g, request),
        "kit": jnp.where(request, row, g["kit"]),
        "hand": jnp.where(request, place, g["hand"]),
        "clip": jnp.where(request, new["clip"], g["clip"]),
        "mags": jnp.where(pick, new["mags"], g["mags"]),
        "estimate": jnp.where(request, new["estimate"], g["estimate"]),
        "racked": jnp.where(request, new["racked"], g["racked"]),
        "fire_mode": jnp.where(request, new["fire_mode"], g["fire_mode"]),
        "uncocked": jnp.where(request, new["uncocked"], g["uncocked"]),
        "changing": g["changing"] & ~request,
        "burst": jnp.where(request, 0, g["burst"]),
        "kind": jnp.where(request, NONE, g["kind"]),
        "reload": jnp.where(request, 0.0, g["reload"]),
        "wait": jnp.where(request, seconds, g["wait"]),
        # A swing under way hits nobody.
        "swing": jnp.where(request, 0.0, g["swing"]),
        "redraw": jnp.where(request, 0.0, g["redraw"]),
    }


def _take_magazine(t: GunTables, g: dict[str, Any], done: Any) -> dict[str, Any]:
    """Finish the magazine reloads in `done`: the chosen magazine goes in, the old one to the end of the list. A clip
    puts loose rounds in instead, as many as fit."""
    mags, clip = g["mags"], g["clip"]
    slots = mags.shape[1]
    first = jnp.argmax(mags > 0, axis=1)
    fullest = jnp.argmax(mags, axis=1)
    chosen = jnp.where(t.next_rule, first, fullest)
    taken = jnp.take_along_axis(mags, chosen[:, None], axis=1)[:, 0]
    kept = ((g["kind"] == TACTICAL) & t.chamber & (clip > 0)).astype(jnp.int32)
    j = jnp.arange(slots)[None, :]
    rest = jnp.take_along_axis(mags, jnp.minimum(j + (j >= chosen[:, None]), slots - 1), axis=1)
    returned = jnp.where(t.drop_partial, 0, clip - kept)
    shifted = jnp.where(j == slots - 1, returned[:, None], rest)
    left = jnp.where(t.drop_partial, 0, clip)
    fits = jnp.where(g["kind"] == TACTICAL, capacity(t), t.magazine) - left
    loose = jnp.where(t.by_round, jnp.minimum(jnp.minimum(t.clip_load, fits), mags[:, 0]), 0)
    return {
        **g,
        "clip": jnp.where(done, jnp.where(t.by_round, left + loose, taken + kept), clip),
        "mags": jnp.where(done[:, None], jnp.where(t.by_round[:, None], mags.at[:, 0].add(-loose), shifted), mags),
        "kind": jnp.where(done, NONE, g["kind"]),
    }


def _low(t: GunTables, g: dict[str, Any]) -> Any:
    """Whose magazine holds few enough rounds for the reload of a low magazine; the chambered round does not count."""
    return g["clip"] - t.chamber <= t.low_ammo


def _fire_gap(t: GunTables, g: dict[str, Any]) -> Any:
    """The seconds from the magazine or clip of the load under way in the gun until the gun can fire."""
    gap = jnp.where(_low(t, g), t.near_fire_gap, t.reload_fire_gap)
    gap = jnp.where(g["kind"] == SECOND_CLIP, t.empty_fire_gap - t.clip_next, gap)
    return jnp.where(g["kind"] == EMPTY, t.empty_fire_gap, gap)


def _with_bipod(t: GunTables, down: Any) -> GunTables:
    """`t` with the reload times of a deployed bipod for the guns whose bipod is `down` (None: nobody has one)."""
    if down is None:
        return t
    # A gun without times of its own for it keeps the others.
    of = jnp.asarray(down) & (t.bipod.max(axis=1) > 0)
    return t._replace(**{name: jnp.where(of, t.bipod[:, i], getattr(t, name)) for i, name in enumerate(BIPOD_TIMES)})


def _loads_by_round(g: dict[str, Any]) -> Any:
    """Who is in the start or the rounds of a round-by-round load, where a fire press can end it."""
    return (g["kind"] >= ROUNDS) & (g["kind"] <= START_UP)


def _start_phase(g: dict[str, Any]) -> Any:
    return (g["kind"] == START) | (g["kind"] == START_UP)


def ordered_mode(t: GunTables, burst: Any, semi: Any) -> Any:
    """The fire mode each agent asks for: burst or semi where its gun has that mode, else the one the gun starts in."""
    single = jnp.where(jnp.asarray(semi) & t.has_semi, SEMI, t.start_mode)
    return jnp.where(jnp.asarray(burst) & (t.burst_rounds > 0), BURST, single)


def mode_after(t: GunTables, mode: Any) -> Any:
    """The fire mode that one press of the fire mode button gives a gun in `mode`: the next of `MODES` that it has."""
    has = jnp.stack([t.has_semi, t.burst_rounds > 0, t.start_mode == AUTO], axis=-1)
    ways = (jnp.asarray(mode)[..., None] + 1 + jnp.arange(len(MODES))) % len(MODES)
    there = jnp.take_along_axis(has, ways, axis=-1)
    found = jnp.take_along_axis(ways, jnp.argmax(there, axis=-1)[..., None], axis=-1)[..., 0]
    return jnp.where(there.any(axis=-1), found, mode).astype(jnp.int32)


def mode_seen(fire_mode: Any, changing: Any) -> Any:
    """What a player knows of the fire mode of its gun, as `MODE_FEATURES` numbers: which one it is in, and whether the
    change to it is still under way."""
    modes = jnp.asarray(fire_mode)[..., None] == jnp.asarray(MODES)
    return jnp.concatenate([modes, jnp.asarray(changing, bool)[..., None]], axis=-1).astype(jnp.float32)


def _change_mode(t: GunTables, g: dict[str, Any], asked: Any, can: Any) -> dict[str, Any]:
    """Presses the fire mode button of the agents in `can` whose gun is not in the mode `asked`."""
    loading = g["kind"] != NONE
    ready = loading | ((g["wait"] < TICK - _SLACK) & (g["queue"] <= 0))
    press = can & (g["fire_mode"] != asked) & ready
    slow = press & ~loading
    return {
        **g,
        "fire_mode": jnp.where(press, mode_after(t, g["fire_mode"]), g["fire_mode"]),
        "wait": jnp.where(slow, jnp.maximum(g["wait"], 0.0) + t.mode_change, g["wait"]),
        "changing": g["changing"] | slow,
    }


def _burst_trigger(t: GunTables, g: dict[str, Any], aiming: Any) -> tuple[Any, Any, Any, Any]:
    """Per agent: whether it fires bursts, whether it fires one round per press, whether its trigger works this tick,
    and the most rounds it may fire. A burst under way goes on without the trigger, and so does the round that a gun
    with a trigger delay has queued."""
    mode, single = g["fire_mode"] == BURST, g["fire_mode"] == SEMI
    under_way = g["queue"] > 0
    trigger = under_way | aiming
    left = jnp.where(under_way, g["queue"], t.burst_rounds)
    limit = jnp.where(mode, jnp.minimum(g["clip"], left), g["clip"])
    # A gun with a delay fires one round of each press.
    limit = jnp.where(t.trigger_delay > 0, jnp.minimum(g["clip"], 1), limit)
    return mode, single, trigger, limit


def _burst_after(
    t: GunTables,
    g: dict[str, Any],
    fired: tuple[Any, Any, Any, Any],
    after: Any,
    *,
    alive: Any,
) -> tuple[Any, dict[str, Any]]:
    """The wait after this tick's rounds and the burst fields: the last round of a burst waits the burst delay
    instead of the fire cycle, and a burst that the magazine or a reload cuts short ends there. `fired`: the burst
    mode, the most rounds allowed, the rounds fired and the magazine after them."""
    mode, limit, shots, clip = fired
    under_way = g["queue"] > 0
    remaining = jnp.where(
        mode & (shots > 0), limit - shots, jnp.where(under_way & ((shots == 0) | mode), g["queue"], 0)
    )
    finished = mode & (shots > 0) & (remaining <= 0)
    keep = (mode | (t.trigger_delay > 0)) & (clip > 0) & alive & (g["kind"] == NONE)
    state = {
        "queue": jnp.where(keep, jnp.maximum(remaining, 0), 0).astype(jnp.int32),
    }
    return after + jnp.where(finished, t.burst_delay - t.cycle, 0.0), state


def _estimate_after(
    g: dict[str, Any], shots: Any, target: Any, key: Any, noise: AmmoNoise, *, present: Any, scale: Any = 1.0
) -> Any:
    """The agent's count of its rounds after this tick's `shots`: one off for each round plus an error that grows
    when an enemy fires at it and with the length of the burst, and a drift with time when `noise` has one. No agent
    believes that it has fewer than no rounds. `scale` (one number or one per agent) is a factor on the error. 1
    leaves the count as it was to the last bit."""
    f = jnp.float32
    sigma = noise.shot + noise.under_fire * targeted_by(shots, target) + noise.per_burst_round * g["burst"].astype(f)
    error = jax.random.normal(key, shots.shape, f) * scale * sigma * jnp.sqrt(shots.astype(f))
    estimate = g["estimate"] - shots.astype(f) + error
    if noise.per_second > 0.0:
        # The error also grows with time, whether or not the agent fires.
        drift = jax.random.normal(jax.random.fold_in(key, 1), shots.shape, f) * (noise.per_second * TICK**0.5)
        estimate = estimate + jnp.where(present, drift + (scale - 1.0) * drift, 0.0)
    return jnp.maximum(estimate, 0.0)


def _load_tick(
    t: GunTables, g: dict[str, Any], *, aiming: Any, live: Any, aim_press: Any
) -> tuple[dict[str, Any], Any]:
    """One tick of the reload under way, and who put rounds in the gun. The gun can fire from a moment inside the tick:
    a gap after the magazine went in, or `Gun.interrupt` after the last round of a round-by-round load."""
    loading, starting = _loads_by_round(g), _start_phase(g)
    # A trigger held since before the load is no press, but with a round in the gun the bot taps the trigger again.
    fired = aiming & ((g["clip"] > 0) | ~g["trigger"])
    # A press of the aim button ends the load too (``CINSWeapon::CheckCancelledReload``); holding it does not.
    stop = g["load_stop"] | (loading & (fired | aim_press) & ~t.no_interrupt)
    busy = (g["kind"] != NONE) & live
    left = jnp.where(busy, g["reload"] - TICK, g["reload"])
    done = busy & (left <= _SLACK)
    second = done & (g["kind"] == SECOND_CLIP)
    magazine = done & ((g["kind"] == TACTICAL) | (g["kind"] == EMPTY))
    gap = _fire_gap(t, g)
    wait = jnp.where(magazine | second, jnp.maximum(g["wait"], TICK + left + gap), g["wait"])
    # The loose rounds after the first clip of a dry gun: a second clip, or fewer than one, which go in one by one once
    # the sequence of the clips has ended.
    more_clips = magazine & t.by_round & (g["kind"] == EMPTY) & (t.clip_next > 0) & (g["mags"][:, 0] > t.clip_load)
    singles = second & (g["mags"][:, 0] < t.clip_load)
    from_dry = (g["kind"] == START) | (g["kind"] == ROUNDS)
    full = jnp.where(from_dry & ~t.start_loads, t.magazine, capacity(t))
    # The tube of a chambered gun is empty at one round.
    first = t.start_loads & (g["clip"] <= t.chamber) & (g["mags"][:, 0] > 0)
    # The round of a dry load shows at the fill event of the start, before the start ends.
    early_gun = (g["kind"] == START) & (t.start_lead > 0)
    early = busy & early_gun & ~done & (left <= t.start_lead) & (g["clip"] == 0) & (g["mags"][:, 0] > 0)
    in_early = early_gun & (g["clip"] > 0)
    round_in = early | (done & loading & (~starting | (first & ~in_early)))
    # A gun that loses its rounds in a reload drops them at the end of the start.
    g = {**g, "clip": jnp.where(done & starting & t.drop_partial & ~in_early, 0, g["clip"])}
    g = _take_magazine(t, g, magazine | (second & ~singles))
    g["kind"] = jnp.where(more_clips, SECOND_CLIP, jnp.where(singles, ROUNDS, g["kind"]))
    clip = g["clip"] + round_in
    mags = g["mags"].at[:, 0].add(-round_in.astype(jnp.int32))
    more = done & loading & (clip < full) & (mags[:, 0] > 0) & ~stop
    last = done & loading & ~more
    kind = jnp.where(more, jnp.where(from_dry, ROUNDS, TOP_UP), jnp.where(last, FINISH, g["kind"]))
    return {
        **g,
        "clip": clip,
        "mags": mags,
        "kind": jnp.where(done & (g["kind"] == FINISH), NONE, kind),
        "reload": left
        + jnp.where(more, t.per_round, 0.0)
        + jnp.where(last, t.finish, 0.0)
        + jnp.where(more_clips, t.clip_next, 0.0)
        + jnp.where(singles, gap + t.per_round - t.finish, 0.0),
        "wait": jnp.where(last, jnp.maximum(wait, TICK + left + t.interrupt), wait),
        "load_stop": stop & ~last,
    }, magazine | second | round_in


def _start_reloads(t: GunTables, g: dict[str, Any], request: Any, *, firing: Any, after: Any = 0.0) -> dict[str, Any]:
    """The state after the reloads that start at the end of a tick, for the agents in `request`. A request needs only
    a spare, as in the game: it may top up a chambered gun, or load a magazine with fewer rounds. It does not work on a
    gun that holds all it can, or while rounds of a burst are still to fire. One asked while the bipod goes down or
    comes up starts when that ends, `after` seconds from now. A press with no spare starts nothing and
    holds the fire for `NO_SPARE_SECONDS`, unless the gun holds a round and the trigger is held (`firing`)."""
    has_spare = jnp.where(t.by_round, g["mags"][:, 0] > 0, g["mags"].max(axis=1) > 0)
    press = request & (g["kind"] == NONE) & (g["clip"] < capacity(t)) & (g["queue"] <= 0)
    start = press & has_spare
    refused = press & ~has_spare & ((g["clip"] == 0) | ~firing)
    dry = g["clip"] == 0
    by_round = jnp.where(t.chamber & ~dry, START_UP, START)
    # A stripper clip goes in only when all of it fits and is there.
    room = t.magazine - jnp.where(dry, 0, g["clip"] - t.chamber)
    clip = (t.clip_load > 0) & (~t.clip_whole | ((room >= t.clip_load) & (g["mags"][:, 0] >= t.clip_load)))
    single = t.by_round & ~clip
    kind = jnp.where(single, by_round, jnp.where(dry, EMPTY, TACTICAL))
    begin = t.first_round - t.per_round + jnp.where(dry, t.chamber_time, 0.0)
    filled = jnp.where(_low(t, g), t.near_empty, t.tactical)
    seconds = jnp.where(single, begin, jnp.where(dry, t.empty, filled))
    return {
        **g,
        "kind": jnp.where(start, kind, g["kind"]),
        "reload": jnp.where(start, seconds + after, g["reload"]),
        "load_stop": g["load_stop"] & ~start,
        "wait": jnp.where(refused, jnp.maximum(g["wait"], NO_SPARE_SECONDS), g["wait"]),
    }


def _cock_time(t: GunTables, g: dict[str, Any]) -> Any:
    """What the draw of each gun in hand takes more because it has not cocked."""
    return jnp.where(g["uncocked"], t.cocking, 0.0)


def _holster_on_ladder(g: dict[str, Any], draw: Any, up: Any) -> tuple[dict[str, Any], Any]:
    """The guns after a tick in which `up` agents are on a ladder, and who still waits for its draw (`draw` seconds)."""
    left = jnp.where(up, draw, g["redraw"])
    holding = left > _SLACK
    return {
        **g,
        "wait": jnp.where(holding, jnp.maximum(jnp.where(up, 0.0, g["wait"]), left), g["wait"]),
        "redraw": jnp.where(up, left, jnp.maximum(left - TICK, 0.0)),
        "racked": g["racked"] | up,
        "kind": jnp.where(up, NONE, g["kind"]),
        "reload": jnp.where(up, 0.0, g["reload"]),
        "load_stop": g["load_stop"] & ~up,
        "changing": g["changing"] & ~up,
        "swing": jnp.where(up, 0.0, g["swing"]),
    }, holding


def _draw_time(t: GunTables, g: dict[str, Any]) -> Any:
    """How long each gun in hand takes to be drawn again, with the cocking of one that has not cocked."""
    deploy = g.get("deploy")
    draw = jnp.where(t.draw > 0, t.draw, DRAW_SECONDS / (1.0 if deploy is None else deploy))
    return draw + _cock_time(t, g)


def _hands_away(
    t: GunTables, g: dict[str, Any], *, fresh: Any, alive: Any, tick: Any, hands_free_at: Any, on_ladder: Any
) -> tuple[dict[str, Any], Any]:
    """The guns after a tick of a throw (`hands_free_at`) and of a ladder (`on_ladder`), and who still draws."""
    f = jnp.float32
    drawing: Any = jnp.bool_(False)
    if hands_free_at is not None:
        # A gun with rounds of a burst still to fire is not put away (``CanHolster``).
        free_in = jnp.where(
            fresh | (g["queue"] > 0), -jnp.inf, hands_free_at - (jnp.asarray(tick) - 1).astype(f) * TICK
        )
        drawn_in = free_in + _draw_time(t, g) - _cock_time(t, g)
        # The cocking goes with that draw: a shot after it must not count the throw again.
        ready_in = drawn_in + jnp.where(drawn_in > _SLACK, _cock_time(t, g), 0.0)
        away, drawing = free_in > _SLACK, ready_in > _SLACK
        g = {
            **g,
            "wait": jnp.where(drawing, jnp.maximum(jnp.where(away, 0.0, g["wait"]), ready_in), g["wait"]),
            "racked": g["racked"] | away,
            "kind": jnp.where(away, NONE, g["kind"]),
            "reload": jnp.where(away, 0.0, g["reload"]),
            "load_stop": g["load_stop"] & ~away,
            "changing": g["changing"] & ~away,
            "swing": jnp.where(away, 0.0, g["swing"]),
        }
    if on_ladder is not None:
        up = jnp.asarray(on_ladder) & alive & (g["queue"] <= 0)
        g, holding = _holster_on_ladder(g, _draw_time(t, g), up)
        drawing = drawing | holding
    return g, drawing


def _queue_delayed(t: GunTables, g: dict[str, Any], *, pressed: Any) -> tuple[dict[str, Any], Any]:
    """A press (`pressed`) of a gun with a trigger delay queues one round and holds the fire for the delay. Returns the
    guns and the seconds from the start of the tick at which the next round can leave."""
    ready = (g["kind"] == NONE) & (g["clip"] > 0) & (g["wait"] < TICK - _SLACK)
    arms = ready & pressed & (t.trigger_delay > 0) & (g["queue"] <= 0)
    wait = jnp.where(arms, jnp.maximum(g["wait"], 0.0) + t.trigger_delay, g["wait"])
    return {**g, "queue": jnp.where(arms, 1, g["queue"]).astype(jnp.int32), "wait": wait}, wait


def gun_tick(
    catalogue: GunTables,
    g: dict[str, Any],
    *,
    alive: Any,
    respawned: Any = False,
    resupplied: Any = False,
    aiming: Any,
    live: Any,
    tick: Any,
    target: Any,
    key: Any,
    noise: AmmoNoise = LEVEL0_AMMO_NOISE,
    noise_scale: Any = 1.0,
    reload_request: Any = False,
    burst: Any = False,
    cancel_reload: Any = False,
    semi: Any = False,
    mode_button: Any = True,
    hands_free_at: Any = None,
    on_ladder: Any = None,
    bipod_down: Any = None,
    bipod_changed: Any = False,
    aim_held: Any = False,
    bipod_left: Any = 0.0,
) -> dict[str, Any]:
    """One tick of every agent's gun in one round. `catalogue` holds the guns the agents' ``kit`` and
    ``pending`` indices pick. `respawned`: the agent began a new life since the last tick, also when it died in that
    tick (``respawned`` of `mapgen.sim.jaxbatch.JaxBatch`), and `resupplied`: it resupplies at the start of this tick
    (`mapgen.sim.jaxresupply`). Both give it the pending gun and a full kit. `aiming`: the agent has a
    target it may shoot now; `live`: the round is not over; `target`: the agent each one aims at.
    `key` draws the errors of the ammo estimate. Returns the new state; its ``shots`` are the rounds fired
    this tick. A swing of a melee weapon is a shot in the tick of its hit test (`SWING_LANDS` after its start), whatever
    the trigger does meanwhile. A death or a switch before it ends the swing.

    The agent's decisions to reload read its estimate of the rounds in the gun, never the true count. Each
    round fired takes one off the estimate plus a random error that grows when an enemy fires at the agent
    and with the length of the burst. A finished reload or a respawn sets the estimate to the true count. A
    gun that is empty when the agent tries to fire clicks, which sets the estimate to 0.

    `reload_request` (per agent) asks for a reload, a press of the key: it starts when the gun was idle before this
    tick too, holds less than its `capacity` and a spare magazine (or a loose round) holds rounds, whatever the agent
    believes, and it takes the gun's tactical or empty time. Nothing else starts a reload: a dry gun stays dry until
    a request.

    A spawn or a resupply leaves the gun unracked, and it waits its rack time from the start of that tick before it
    can fire.

    `burst` (per agent): the agent asks for burst mode; it applies to a weapon that has one. `semi` (the same): it asks
    for one round per press; it applies to a weapon that has a semi mode. With neither, it asks for the mode the gun
    starts in. `mode_button`: the agent can press the fire mode button (it holds this gun, not its launcher).

    `hands_free_at` (per agent, seconds; None: nobody throws): when the grenade of the agent's last throw leaves its
    hand. Until then the gun is put away, which stops a reload and a first draw. Then the agent draws the gun again: it
    fires no round and starts no reload before its draw time has passed.

    `on_ladder` (per agent; None: no ladders): the agent's move type is the ladder's. The game holsters the gun as the
    move type becomes that and deploys it again as it ends (static read of ``CINSPlayer::OnLadderMount`` and
    ``OnLadderDismount``), so a reload and a first draw stop, and the gun fires no round and starts no reload before its
    draw time has passed since the ladder. ``redraw`` holds what is left of that time.

    `bipod_down` (per agent; None: no bipods): the agent's bipod is deployed, and its reload takes the times for that
    (`GunTables.bipod`). `bipod_changed`: it goes down or comes up in this tick, which stops a reload (static read of
    ``CINSWeapon::ToggleBipod``). `bipod_left` (per agent): the seconds from the end of this tick until the bipod is at
    rest; a reload asked for before that starts then.

    `aim_held` (per agent): the order holds the aim button. A new press ends a round-by-round load after the round under
    way, as a press of the trigger does.

    A bolt or pump gun that is put away (a switch, a throw, a ladder) before the cycle after its shot has passed cocks
    after its next draw (``uncocked``, static read of ``CINSWeaponBallistic::OnHolster`` and ``CanAttack``).

    A gun with a trigger delay queues one round on a press and fires it when the delay has passed, with or without the
    trigger (static read of ``CINSWeaponBallistic::PrimaryAttack``)."""
    f = jnp.float32
    # A press during a reload does nothing, also when that reload ends in this tick.
    reload_request = jnp.asarray(reload_request) & (g["kind"] == NONE)
    # A respawned or resupplied agent takes its pending gun and has a full kit; a dead one stops reloading.
    fresh = alive & (jnp.asarray(respawned) | resupplied)
    swap = fresh & (g["pending"] >= 0)
    kit = jnp.where(swap, g["pending"], g["kit"])
    deploy = g.get("deploy")
    t = _with_bipod(agent_tables(catalogue, kit, deploy, g.get("no_rack")), bipod_down)
    cancel_reload = jnp.asarray(cancel_reload) | bipod_changed
    g = {
        **g,
        "kit": kit,
        "pending": jnp.where(swap, -1, g["pending"]),
    }
    g = {
        **g,
        "clip": jnp.where(fresh, t.start_rounds, g["clip"]),
        "estimate": jnp.where(fresh, t.start_rounds.astype(f), g["estimate"]),
        "burst": jnp.where(fresh, 0, g["burst"]),
        "queue": jnp.where(fresh, 0, g["queue"]),
        "mags": jnp.where(fresh[:, None], t.start_mags, g["mags"]),
        "wait": jnp.where(fresh, t.rack, g["wait"]),
        "racked": g["racked"] & ~fresh,
        # A cancelled reload (a switch to a grenade) stops at once and loads nothing: the clip keeps its count.
        "kind": jnp.where(fresh | ~alive | cancel_reload, NONE, g["kind"]),
        "reload": jnp.where(fresh | ~alive | cancel_reload, 0.0, g["reload"]),
        "trigger": g["trigger"] & ~fresh,
        "load_stop": g["load_stop"] & ~(fresh | ~alive | cancel_reload),
        "fire_mode": jnp.where(swap, t.start_mode, g["fire_mode"]),
        "changing": g["changing"] & ~fresh,
        "redraw": jnp.where(fresh | ~alive, 0.0, g["redraw"]),
        "uncocked": g["uncocked"] & ~fresh & alive,
    }
    if t.melee is not None:
        # A knife has no ammunition: it is ready for another swing in every tick.
        swings = t.melee[:, 0] > 0
        g = {
            **g,
            "clip": jnp.where(swings & alive, t.start_rounds, g["clip"]),
            "estimate": jnp.where(swings & alive, t.start_rounds.astype(f), g["estimate"]),
            "swing": jnp.where(swings & alive & ~fresh, g["swing"], 0.0),
        }
    g, drawing = _hands_away(
        t, g, fresh=fresh, alive=alive, tick=tick, hands_free_at=hands_free_at, on_ladder=on_ladder
    )
    aim_held = jnp.broadcast_to(jnp.asarray(aim_held, bool), g["aim_held"].shape)
    g, loaded = _load_tick(t, g, aiming=aiming, live=live, aim_press=aim_held & ~g["aim_held"])
    g = _change_mode(t, g, ordered_mode(t, burst, semi), alive & live & mode_button)
    # Fire: every cycle that starts inside this tick, while rounds last.
    g, wait = _queue_delayed(t, g, pressed=aiming & alive & live)
    mode, single, trigger, limit = _burst_trigger(t, g, aiming)
    can = trigger & alive & live & (g["kind"] == NONE) & (g["clip"] > 0) & (wait < TICK - _SLACK)
    cycle = jnp.where(single, jnp.maximum(t.cycle, _PRESS_SECONDS), t.cycle)
    cycles = jnp.floor((TICK - _SLACK - wait) / cycle).astype(jnp.int32) + 1
    shots = jnp.where(can, jnp.minimum(cycles, limit), 0)
    clip = g["clip"] - shots
    # The agent's count: one off for each round fired plus an error, 0 when the gun clicks empty, and the
    # true count after a reload.
    click = aiming & alive & live & (g["kind"] == NONE) & (g["clip"] == 0)
    estimate = _estimate_after(g, shots, target, key, noise, present=alive & live, scale=noise_scale)
    estimate = jnp.where(loaded, clip.astype(f), jnp.where(click, 0.0, estimate))
    burst = jnp.where(shots > 0, g["burst"] + shots, 0)
    after = wait + shots.astype(f) * cycle - TICK
    after, burst_state = _burst_after(t, g, (mode, limit, shots, clip), after, alive=alive)
    wait = jnp.where(shots > 0, after, wait - TICK)
    shot_at = jnp.where(shots > 0, (jnp.asarray(tick) - 1).astype(f) * TICK + g["wait"], -1.0)
    swing = g["swing"]
    if t.melee is not None:
        # A swing counts as this gun's shot in the tick in which it meets its target, not in that of the press.
        lands = swings & swing_lands(g)
        begun = swings & (shots > 0)
        shot_at = jnp.where(swings, jnp.where(lands, (jnp.asarray(tick) - 1).astype(f) * TICK + swing, -1.0), shot_at)
        shots = jnp.where(swings, lands.astype(shots.dtype), shots)
        swing = jnp.where(begun, g["wait"] + SWING_LANDS, swing)
        swing = jnp.where(swings, jnp.maximum(swing - TICK, 0.0), 0.0)
    g = {
        **g,
        "clip": clip,
        "wait": jnp.maximum(wait, 0.0),
        "shots": shots,
        "shot_at": shot_at,
        "swing": swing.astype(f),
        "estimate": estimate,
        "burst": burst,
        # The first draw has ended.
        "racked": g["racked"] | (shots > 0) | (wait <= _SLACK),
        "trigger": aiming,
        "aim_held": aim_held,
        # The shot of a bolt or pump gun leaves it to cock, until the cycle has passed. An empty one does not cock.
        "uncocked": (g["uncocked"] & (wait > _SLACK)) | ((shots > 0) & (clip > 0) & (t.cocking > 0)),
        # The first round after a change starts the fire cycle's wait: the change is over.
        "changing": g["changing"] & (shots == 0) & (wait > _SLACK),
        **burst_state,
    }
    after = jnp.maximum(jnp.asarray(bipod_left, jnp.float32), 0.0)
    return _start_reloads(t, g, reload_request & alive & live & ~drawing, firing=aiming, after=after)


# The `NOISE_PHASES` of each kind of reload: none, tactical, empty, rounds, top up, the two starts, the end and the
# second clip (no gesture of a clip load has a sound).
_KIND_PHASE: Final = tuple(
    NOISE_PHASES.index(name)
    for name in (
        "",
        "reload",
        "reload_empty",
        "reload_insert",
        "reload_insert",
        "reload_start_empty",
        "reload_start",
        "reload_end",
        "",
    )
)
if len(_KIND_PHASE) != SECOND_CLIP + 1:
    raise AssertionError("each kind of reload needs its phase: an index past the end would play the last one")
_ATTACK_END: Final = NOISE_PHASES.index("attack_end")


def noise_state(shape: tuple[int, ...]) -> dict[str, np.ndarray[Any, Any]]:
    """The state of `gun_noise` before the first tick: the phase of each gun's handling that others hear, the seconds
    since it began, its length, and whether the hammer is down after a dry click."""
    return {
        "phase": np.zeros(shape, np.int32),
        "at": np.zeros(shape, np.float32),
        "length": np.zeros(shape, np.float32),
        "down": np.zeros(shape, bool),
    }


def gun_noise(
    t: GunTables,
    held: dict[str, Any],
    g: dict[str, Any],
    clock: dict[str, Any],
    *,
    alive: Any,
    fresh: Any,
    aiming: Any,
    bipod_down: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """The loudest sound each agent's gun makes in this tick that others hear (A, a share of a step's gain; 0 for none),
    and the new `noise_state`. `held` is the gun state of the last tick and `g` that of `gun_tick` after this one, `t`
    the tables of the guns in hand. A reload's sounds follow the reload that the gun plays: a phase begins when the kind
    of the load changes or its time is set again, and lasts the time it then has left, with the gap after a magazine,
    so the bolt that comes after the magazine is heard at its time. A reload that is broken off, a switch and a death
    end it. A bolt or a pump is worked over the cycle after each shot. A dry gun clicks once, until it is loaded or put
    away."""
    t = _with_bipod(t, bipod_down)
    kind = g["kind"]
    begun = alive & (kind != NONE) & ((kind != held["kind"]) | (g["reload"] > held["reload"] + TICK / 2))
    same = g["kit"] == held["kit"]
    shot = (g["shots"] > 0) & (kind == NONE) & (t.noise[:, _ATTACK_END, 0, 1] > 0.0)
    broken = ~alive | fresh | ~same | ((kind == NONE) & (held["kind"] != NONE) & (held["reload"] > TICK + _SLACK))
    gap = jnp.where((kind == EMPTY) | (kind == TACTICAL), _fire_gap(t, g), 0.0)
    anew = begun | shot
    phase = jnp.where(
        begun,
        jnp.asarray(_KIND_PHASE, jnp.int32)[kind],
        jnp.where(shot, _ATTACK_END, jnp.where(broken, 0, clock["phase"])),
    )
    length = jnp.where(begun, g["reload"] + gap, jnp.where(shot, t.cycle, clock["length"]))
    at = jnp.where(anew, 0.0, clock["at"] + TICK)
    last = jnp.where(anew, -1.0, clock["at"])
    events = jnp.take_along_axis(t.noise, phase[:, None, None, None], axis=1)[:, 0]
    times = events[..., 0] * length[:, None]
    now = (times > last[:, None]) & (times <= at[:, None])
    loud = jnp.where(now, events[..., 1], 0.0).max(axis=1)
    click = aiming & alive & (kind == NONE) & (g["clip"] == 0) & (g["wait"] < TICK) & ~(clock["down"] & same)
    loud = jnp.maximum(loud, jnp.where(click, t.dry_noise, 0.0))
    down = ((clock["down"] & same & ~fresh) | click) & (g["clip"] == 0)
    return jnp.where(alive, loud, 0.0), {"phase": phase, "at": at, "length": length, "down": down}


def draws_line(tracer: Any, left: Any, shots: Any) -> Any:
    """A: a round of this tick draws a line that others see. `tracer` is A x 2 (`GunTables.tracer`), `left` the rounds
    in the gun after the tick and `shots` the rounds fired in it."""
    every, last = tracer[:, 0], tracer[:, 1]
    step = jnp.maximum(every, 1)
    multiple = (every > 0) & ((left + shots) // step > left // step)
    return (shots > 0) & (multiple | (left < last))


def targeted_by(shots: Any, target: Any) -> Any:
    """1.0 for each agent that an agent firing this tick aims at, else 0.0."""
    return jnp.zeros(shots.shape[0], jnp.float32).at[target].max((shots > 0).astype(jnp.float32))


def racking_now(g: dict[str, Any]) -> Any:
    """Who is waiting for its gun's rack: unracked and not able to fire yet."""
    return ~g["racked"] & (g["wait"] > _SLACK)


def magazines_carried(t: GunTables, g: dict[str, Any]) -> Any:
    """What a player can feel of its spares: the carried magazines that hold rounds, or the loose rounds of
    a round-by-round weapon."""
    return jnp.where(t.by_round, g["mags"][:, 0], (g["mags"] > 0).sum(axis=1)).astype(jnp.int32)


def spare_loads(t: GunTables, g: dict[str, Any]) -> Any:
    """`magazines_carried` in full loads of the gun, so that one scale fits every gun: the magazines that hold rounds,
    or the loose rounds of a round-by-round weapon as a share of its tube (24 shells for a tube of 8 are 3)."""
    carried = magazines_carried(t, g).astype(jnp.float32)
    return jnp.where(t.by_round, carried / jnp.maximum(t.magazine, 1), carried)


__all__ = [
    "BODY_RADIUS",
    "EMPTY",
    "FINISH",
    "NONE",
    "ROUNDS",
    "START",
    "START_UP",
    "SWING_LANDS",
    "TACTICAL",
    "TOP_UP",
    "GunTables",
    "agent_tables",
    "capacity",
    "cone_closeness",
    "deal_guns",
    "gun_list",
    "gun_state",
    "gun_tables",
    "gun_tick",
    "kit_used",
    "magazines_carried",
    "next_gun",
    "put_away",
    "put_guns",
    "racking_now",
    "rounds_carried",
    "spare_loads",
    "stray_chances",
    "swing_lands",
    "switch_guns",
    "switch_seconds",
    "takes_spares",
]
