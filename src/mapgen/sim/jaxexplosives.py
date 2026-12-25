"""Thrown grenades, launchers, blasts and smoke on the JAX core: the rules of `mapgen.sim.explosive_use`.

`JaxExplosives` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before `JaxCheckpointRules` in the hook
list, so an attacker's launcher hit on a cache counts in the same tick. With smoke on, its setup adds the clouds to the
core state (``smoke_center``, ``smoke_until``) and sets the batch's `smoke_radius`, and the batch's sight then
lets no line through a cloud. With launchers on, it publishes the area each attacker's launcher hit this tick
(``cache_lost``, the health that the cache of each stage loses in this tick) for the checkpoint rules.

A player's throw carries the thrower's own velocity, and the aim leads for it (`grenadeenv.aimed`). At the release the
hook reads the landing table again from where the thrower is then, so the grenade lands at the target. When no arc goes
from there to the target, the throw is that of the press: its landing point moves by the way the thrower went since, and
by the horizontal velocity times the seconds the grenade is in the air. The point stops at a wall, by the rule of the
launcher rounds: where no nav area is, or where the area under it does not see the area it started over.

A charge (`c4`) is thrown like a grenade and then lies where it landed (`charge_state`), `CHARGES` per player. The
player sets them off with ``detonate_request`` (`grenadeenv.TRIGGER_DRAW` seconds to take the trigger and press it) and
each goes off its fuse later, through the slot of the charges: one per round and tick, the next one a tick later. These
rules are static reads of `CINSRemoteBase` and `CGrenadeRemoteBase`: a press sets off all charges of the player at any
distance. When the player dies the weapon goes and takes its charges along, but not one whose trigger was pressed
already. So a charge whose thrower dies before it lands is gone too. The blast of an enemy or of the owner that reaches
a lying charge sets it off as well, `grenadeenv.HIT_FUSE` seconds later; such a charge still goes with its owner.
Instead of a throw an attacker can plant the charge on a surface close to the eye (``plant_request``), and an owner can
take a lying charge back (``take_back_request``): `JaxExplosives._plant_and_take_back`.

Blasts and fire ticks hurt a player by one rule, the engine's (`CINSRules::RadiusDamage`, static read). The distance
goes from 1 unit above the origin of the explosive (`REST_HEIGHT` over the floor for a grenade that lies on it) to
the player's eye, at the height of its stance, and the damage falls in a
straight line with it, to 0 at the radius. One line goes from the explosion to the eye:

- with a wall on the line and the eye farther from the explosion than the explosive's penetration radius, there is no
  damage;
- with a wall on the line and a nearer eye, or with another player on the line, a share of the damage is off
  (`BODY_SHARE`, once). The game takes that share for all that has no physics object.

The walls are those of the batch's hull and sight fields (`mapgen.sim.hullfield.blast_lines`), so no player clip. A
batch without a field knows its walls only between areas, so there the blast table of the areas decides.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    breakage,
    deafness,
    directhit,
    sprinklers,
    supply,
    throwtimes,
    turning,
    viewpunch,
    water,
    weapon_timings,
)
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.constants import FULL_HEALTH, TICK
from mapgen.sim.explosive_use import (
    ALL_KINDS,
    BUNDLE,
    C4,
    CHARGES,
    DANGERS,
    DUST_ROWS,
    EYE_HEIGHT,
    FIRE,
    FIRE_KINDS,
    FLASH,
    FRAG,
    GONE_OFF,
    INCENDIARY,
    LAUNCHER,
    NOTHING,
    PENDING,
    SMOKE,
    VIEW_MEMORY,
    WAITING,
    ExplosiveSettings,
    defer_launches,
    driven_yaw,
    dust_of,
    flash_blinds,
    flash_rise,
    flash_stop_end,
    remembered_view_point,
    stand_in_yaw,
    ticks,
    turned_view,
)
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.fire import (
    FIRE_RING,
    FLAME_DAMAGE,
    FLAME_SECONDS,
    FLAME_TICK_SECONDS,
    SPREAD_RADIUS,
    SPREAD_SECONDS,
    FireValues,
    flame_places,
)
from mapgen.sim.firesight import value_rows
from mapgen.sim.flash import FLASH_DELAY, FLASH_RADIUS, FLASH_SECONDS_SHARE, USUAL_FLASH
from mapgen.sim.flashlines import flash_shares
from mapgen.sim.grenadeenv import (
    BLAST_RISE,
    BODY_SHARE,
    CHARGE,
    CHARGE_RELEASE,
    ENTITIES,
    FUSE_START,
    FUSE_STARTS,
    GRAVITIES,
    HIT_FUSE,
    LEAD_PASSES,
    MAX_COOK,
    MOLOTOV_RELEASE,
    PLANT_REACH,
    PLANT_READY,
    PLANT_SECONDS,
    RELEASE,
    RELEASES,
    REST_HEIGHT,
    SHAPES,
    STOCK_PRESS_SECONDS,
    TRIGGER_DRAW,
    press_seconds,
    throw_speeds,
)
from mapgen.sim.grenadetable import no_panes
from mapgen.sim.guns import BOT_PRIME_RATE, bot_team
from mapgen.sim.hullfield import STANCE_HEIGHTS, _boxes_solid, blast_lines, players_on_line
from mapgen.sim.jaxdrops import UseBox, finds_own, ray_box
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    aim_noise,
    allowed_throws,
    idle_intents,
)
from mapgen.sim.jaxprotection import unshielded
from mapgen.sim.jaxresupply import friendly_factor, in_own_spawn_zone, spawn_zone_table
from mapgen.sim.jaxsuppression import BLAST_RISE as SUPPRESSION_RISE
from mapgen.sim.joined import host_table, shape_of
from mapgen.sim.launcher_flight import (
    KIT_LAUNCHERS,
    acts_as,
    area_grid,
    area_under,
    deafens,
    flight_times,
    kit_rounds,
    launcher_in_use,
)
from mapgen.sim.launchers import load_table
from mapgen.sim.mapshare import map_group, shared_arrays
from mapgen.sim.sightfield import RISE
from mapgen.sim.thrown import Touch, kind_of, thrown_names, values
from mapgen.sim.utilityorder import area_boxes

# The random stream of the launcher aim and spread draws (`jax.random.fold_in` of the tick's key).
LAUNCH_STREAM = 23
SET_OFF_STREAM = 29
# From the damage that sets a lying grenade off to its blast, and the range of the factor that the game draws on it.
# Static read of `explosiveDefinition_t` (`ReactionDelay`, which no theater file sets) and of
# `CBaseDetonator::Event_Killed`.
SET_OFF_SECONDS: Final = 0.25
SET_OFF_DRAW: Final = (0.8, 1.2)
# ... and of the ways in which grenades fly off the players that they touch.
TOUCH_STREAM = 24

# A blast is measured to the middle of the cache's box, this far above its origin (logged losses of an m67 and an RPG-7
# with the place of each explosion).
CACHE_MIDDLE = 17.3
# A fire is measured to a point this far to the near side of the middle. It is a fit to the measured losses to a molotov
# and an AN-M14 at 50 and 200 units (`cache.attacker.fire.*`), which also show that the first hit of a fire grenade
# takes nothing from a cache.
CACHE_FIRE_HALF_WIDTH = 24.7

# The blast of a cache that is destroyed: the defaults of `ins_cache_explosion_damage` and `ins_cache_explosion_radius`,
# which the server's config leaves alone. It starts at the origin of the cache and goes through no wall.
CACHE_BLAST_DAMAGE: Final = 1000.0
CACHE_BLAST_RADIUS: Final = 256.0

# How many points of a moving thrower's shift are tested for a wall: about 16 units apart for a sprint and a long throw.
SHIFT_STEPS = 32
# The longest way (units) that a grenade is carried: a run from the press to the release and the flight at that speed.
SHIFT_REACH = 1500.0

# `hands_free_at` of an agent that has thrown nothing in this life, in seconds: long before the round.
NEVER_THREW: Final = -1000.0

# How many smoke clouds of the players a round holds at once: a new one takes a free place, or that of the oldest.
SMOKE_PLACES = 8

# Seconds from the death of its holder until a dropped molotov reaches the ground and breaks (measured).
DROP_SECONDS = 0.4687
# A thrown item of a kit plays the values of its own theater entry (`mapgen.sim.thrown`): each slot holds the index of
# its item (``land_item``; -1 for the kind's own values), and the tables by kind go on with a row for each item, after
# the row of the cache. A kit's items are listed in ``kit_items`` by kind: place n - 1 is thrown when n are left. A
# player's charge is the first of their kit's (``charge_item``).
#
# A frag that goes off at its first contact flies as the molotov does (the same speed and gravity, and it too goes
# off there), so it reads the molotov's column of the landing table, but leaves the hand when a frag does. At a whole
# pane the molotov goes off and the frag does not: it reads where the throw ends behind it
# (`grenadetable.Through.past`).
_CONTACT_COLUMN: Final = list(ENTITIES).index("molotov")
_CONTACT_SHIFT: Final = int(np.round(MOLOTOV_RELEASE / TICK) - np.round(RELEASE[0] / TICK))

CHARGE_KEYS: Final = ("charge_state", "charge_tick", "charge_at", "charge_area", "charge_pane")
# What a player's charge does (`charge_state`): there is none, it lies, its owner sets it off, a blast did, or its owner
# is dead.
NO_CHARGE, LYING, SET_OFF, HIT, OWNERLESS = range(5)
# The seconds from its owner's death until a charge is gone; it can no longer go off (`OWNERLESS`).
OWNERLESS_SECONDS: Final = 0.5
PLANT_TICKS, PLANT_READY_TICKS = ticks(PLANT_SECONDS), ticks(PLANT_READY)
TRIGGER_DRAW_TICKS, HIT_FUSE_TICKS = ticks(TRIGGER_DRAW), ticks(HIT_FUSE)

# The team whose charge is a C4; that of the other one is an IED, which cannot be planted.
SECURITY_TEAM: Final = 2
# The box of a lying charge (its collision bounds).
CHARGE_BOX: Final = UseBox((2.0, 2.0, 3.5), 0.0)
# The ways a bot looks for a surface to plant its charge on: every 22.5 degrees around, level, down and steeply down.
_TURNS, _PITCHES = np.radians(np.arange(16) * 22.5), np.radians([0.0, 40.0, 75.0])
PLANT_WAYS: Final = np.asarray(
    [(np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)) for p in _PITCHES for y in _TURNS], np.float32
)
# How far apart the points are at which the ray to a surface is read, and how near the eye the surface that a bot picks
# is: an aim that is a few degrees off still meets it.
PLANT_STEP: Final = 2.0
PLANT_PICK: Final = 42.0
# The box of a weapon cache around its origin: the hull of its model `wcache_sec_01`, whose middle is the one that the
# game reported for a placed cache. The map export holds no angles of a cache: 4 of the 5 on the stock maps have none.
CACHE_BOX: Final = ((-57.4, -35.2, -0.7), (47.4, 33.8, 35.4))

# A simulation tick in whole milliseconds.
TICK_MS = round(TICK * 1000)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State


def _both_stances(batch: JaxBatch, tables: Any, read: Any, dtype: Any) -> np.ndarray[Any, Any]:
    """`read` of the throws of a map from a standing and from a prone thrower, one after the other (no throw for a prone
    one without such a table)."""
    standing = tables.landing
    assert standing is not None
    prone = tables.landing_prone
    if prone is None:
        prone = standing._replace(valid=np.zeros_like(standing.valid), through=no_panes())
    parts = [np.asarray(read(t)) for t in (standing, prone)]
    if tables.targets is not None:
        parts = [np.pad(t, [(0, 0), (0, 1), *[(0, 0)] * (t.ndim - 2)]) for t in parts]
    return np.stack([batch.padded(t, 0, (0, 1)) for t in parts]).astype(dtype)


def held_items(listed: Any, count: Any) -> Any:
    """The item that a player uses next (`thrown.thrown_names`, -1: none, the values of the kind): `listed` is a row or
    rows of ``kit_items`` (the places of one kind last), and `count` how many are left, of the same shape without the
    places. A player's charge is not counted down here: it is place 0 of the kind `c4`."""
    places = listed.shape[-1]
    at = jnp.clip(count - 1, 0, places - 1)
    item = jnp.take_along_axis(listed, at[..., None], axis=-1)[..., 0]
    return jnp.where((count >= 1) & (count <= places), item, -1)


class ItemValues(NamedTuple):
    """What thrown items do (`JaxExplosives.item_values`), each with the shape of the items asked for."""

    damage: Any
    radius: Any
    penetration_radius: Any
    fuse_ticks: Any  # 0: no timer
    contact: Any  # whether it goes off at its first contact
    arm_ticks: Any
    throw_speed: Any  # by a standing and by a prone thrower: 2 x the items


class ItemTimes(NamedTuple):
    """When thrown items leave the hand and their fuses start (`item_times`), in ticks of the simulator, one row for
    each row of the value tables (`JaxExplosives._profile`: the kinds, then one unused row, then `thrown.thrown_names`).
    A thrower is of the bot team or not, and is a stock bot or not."""

    release: np.ndarray[Any, Any]  # rows x bot team x stock bot x (overhand, underhand): press to release
    delay: np.ndarray[Any, Any]  # rows x (overhand, underhand): from the end of a longer hold to the release
    fuse: np.ndarray[Any, Any]  # rows x bot team: press to the start of the fuse of an overhand throw
    charge: np.ndarray[Any, Any]  # rows x 3: `throwtimes.ChargeTimes`; those of the usual charge where the row is none


def item_times(kinds: Sequence[str]) -> ItemTimes:
    """Each item's own times (`mapgen.sim.throwtimes`); a kind has those of its usual item. An explosive without them (a
    charge, a launcher) takes its theater kind's place in the tables, the same for every thrower."""

    def row(name: str | None, kind: str | None) -> tuple[Any, Any, Any, Any]:
        charge = [ticks(s) for s in throwtimes.charge_times(name if kind == "c4" else None)]
        times = None if kind is None else throwtimes.of(name, kind)
        if times is None:
            plain = (CHARGE_RELEASE,) * 2 if kind == "c4" else RELEASE
            return [[[ticks(s) for s in plain]] * 2] * 2, [0, 0], [ticks(FUSE_START[0])] * 2, charge
        rates = (1.0, BOT_PRIME_RATE)
        release = [
            [[ticks(times.release(u, rate, hold)) for u in (0, 1)] for hold in (0.0, STOCK_PRESS_SECONDS)]
            for rate in rates
        ]
        delay = [ticks(d * weapon_timings.TICK) for d in times.delay]
        return release, delay, [ticks(times.fuse_start(rate)) for rate in rates], charge

    rows = [row(None, kind) for kind in kinds] + [row(None, None)]
    rows += [row(name, str(kind_of(name))) for name in thrown_names()]
    rows += [row(None, None)] * len(KIT_LAUNCHERS)
    return ItemTimes(*(np.asarray(column, np.int32) for column in zip(*rows, strict=True)))


def _hands(core: State, eyes: Any) -> Any:
    """A x 3: where each agent's grenade leaves the hand: the eye, or in a lean the eye of the stance moved as the shot
    start moves (`CINSGrenadeBase::GetGrenadeOrigin`: aside by the lean, and down)."""
    if "shot_from" not in core:
        return eyes
    lean = core["shot_from"] - core["positions"]
    height = jnp.where(core.get("crouched", False), jnp.float32(CROUCH_EYE_HEIGHT), jnp.float32(STAND_EYE_HEIGHT))
    if "prone" in core:
        height = jnp.where(core["prone"], jnp.float32(PRONE_EYE_HEIGHT), height)
    leaned = core["positions"] + lean + height[:, None] * jnp.asarray([0.0, 0.0, 1.0], jnp.float32)
    return jnp.where((lean != 0.0).any(axis=-1)[:, None], leaned, eyes)


def _next_charge(charge: State, moves: Any) -> State:
    """`charge` after the second charge of each player in `moves` (A) became the first, and the second is none."""
    agents, out = moves.shape[0], {}
    # What the player's hands still do holds back the trigger of the charge that lies too.
    lies = charge["charge_state"][agents:] == LYING
    ready = jnp.where(lies, jnp.maximum(*charge["charge_tick"].reshape(CHARGES, -1)), charge["charge_tick"][agents:])
    charge = {**charge, "charge_tick": charge["charge_tick"].at[agents:].set(ready)}
    for name, held in charge.items():
        first, second = held[:agents], held[agents:]
        empty = NO_CHARGE if name == "charge_state" else 0
        at = moves[:, None] if held.ndim > 1 else moves
        out[name] = jnp.concatenate([jnp.where(at, second, first), jnp.where(at, empty, second)]).astype(held.dtype)
    return out


def _lay(charge: State, lays: Any, laid: State) -> State:
    """`charge` after each player in `lays` (A) laid the charge `laid` (its values for each player or for all): it is
    their first, and one that still lies becomes the second."""
    agents, out = lays.shape[0], {}
    stays = lays & (charge["charge_state"][:agents] != NO_CHARGE)
    for name, held in charge.items():
        first, second = held[:agents], held[agents:]
        wide = held.ndim > 1
        new, old = (lays[:, None], stays[:, None]) if wide else (lays, stays)
        out[name] = jnp.concatenate([jnp.where(new, laid[name], first), jnp.where(old, first, second)])
        out[name] = out[name].astype(held.dtype)
    return out


def _can_lay(charge: State, tick: Any) -> Any:
    """A: whose hands are ready for a charge: fewer than `CHARGES` lie, none is set off, and the time of the last use is
    over (after a throw, that until the trigger is ready)."""
    first, second = charge["charge_state"].reshape(CHARGES, -1)
    free = ((first == NO_CHARGE) | (first == LYING)) & (second == NO_CHARGE)
    return free & (charge["charge_tick"][: first.shape[0]] <= tick)


class JaxExplosives(ExplosiveSettings):
    """The explosives hook of the JAX core; it takes the arguments of `ExplosiveSettings`.

    With `policy_throws`, the hook also carries out the throws a learned policy asks for
    (`mapgen.sim.jaxbatch.JaxPolicies` publishes them): each agent has one extra command slot, and a request
    for a kind the agent holds, on an area of the map, fills it in the tick it is made, unless the agent's
    last throw is still in the air. The throw then follows the rules of any command. A request the agent
    cannot make (`mapgen.sim.jaxmotor.allowed_throws`) does nothing and uses nothing."""

    def __init__(
        self,
        *args: Any,
        policy_throws: bool = False,
        charge_hold: bool = False,
        uncooked: Sequence[bool] | None = None,
        bots_flee: bool = False,
        view_turns: bool = False,
        record_victims: bool = False,
        record_damage: bool = False,
        spawn_areas: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # With `record_victims`, the state holds ``command_victims`` (commands x agents): who each command's blast
        # killed in the last tick, so a host can credit the thrower. Off, the state and the program are unchanged.
        if record_victims and not policy_throws:
            raise ValueError("recording blast victims needs policy throws")
        self.record_victims = record_victims
        # The thrown items and, after them, the round of each launcher that a kit can hold (``land_item``).
        table = load_table()
        self._items = tuple(values(name) for name in (*thrown_names(), *(table[n]["weapon"] for n in KIT_LAUNCHERS)))
        self._item_kinds = (*(str(kind_of(name)) for name in thrown_names()), *("launcher" for _ in KIT_LAUNCHERS))
        self._first_round = len(thrown_names())
        # The kind whose effect each of them has where it goes off: a round of a launcher can burn or smoke.
        rounds = tuple(acts_as(table[name]) for name in KIT_LAUNCHERS)
        self._item_acts = (*self._item_kinds[: self._first_round], *rounds)
        # A `fire_values` that the caller gives holds for the fires of the items too.
        given = kwargs.get("fire_values")
        self._fire_given = None
        if isinstance(given, FireValues):
            self._fire_given = dict.fromkeys(FIRE_KINDS, given)
        elif given is not None:
            self._fire_given = dict(given)
        # With `record_damage`, the state also holds ``command_damage`` (commands x agents, float): the health each
        # command's blast took from each agent in the last tick. Only an exam reads it, so training leaves it off.
        if record_damage and not record_victims:
            raise ValueError("recording blast damage needs the blast victims")
        self.record_damage = record_damage
        # Whether the spawn zones of the map's stages are the game's spawn areas. Off for a training region, whose
        # stage only says where bots may appear: no agent is then in a spawn area.
        self.spawn_areas = spawn_areas
        self.policy_throws = policy_throws
        self.charge_hold = charge_hold
        # Per agent, whether it lets a grenade go as soon as it can, as the game's own bots do. The others cook it.
        self.uncooked = tuple(uncooked or ())
        # Publish what lies on the ground (`_dangers`), from which the game's own bots run.
        self.bots_flee = bots_flee
        if self.features.c4 and not policy_throws:
            raise ValueError("a charge flies by the landing table, so it needs policy throws")
        # With `view_turns`, the view the flash uses turns at the level-0 motor's standing turn limit toward the
        # nearest enemy in sight, else where an enemy was last seen or fire was heard (`VIEW_MEMORY` seconds), else
        # the move; the sight memory hook must publish the view (`JaxSightMemory(publish_view=True)`).
        self.view_turns = view_turns

    def throw_reach(self, kind: int) -> np.ndarray[Any, Any]:
        """2 x areas x targets, on the host: whether a standing, then a prone player in an area can throw a `kind` at a
        target of the landing table (every area, or its `targets`). It is copied from the device once a kind: level 1
        reads a few rows of it at every decision."""
        if kind not in self._throw_reach:
            self._throw_reach[kind] = host_table(self._land_valid)[..., int(self._land_kind[kind])]
        return self._throw_reach[kind]

    def reaches(self, kind: int, lying: Any, here: Any, there: Any) -> np.ndarray[Any, Any]:
        """Whether a throw of `kind` gets from the area index `here` to `there`, on the host, by a standing (`lying` 0)
        or a prone (1) thrower. A table of some targets has a column for each of them, and the table of a round
        without throws has one row for all: an index past its end reads the last one, as on the device."""
        reach = self.throw_reach(kind)
        column = np.asarray(self._land_target)[there]
        return np.asarray(reach[lying, np.minimum(here, reach.shape[1] - 1), np.minimum(column, reach.shape[2] - 1)])

    @property
    def area_index(self) -> Any:
        """The row of each nav area id, -1 for an id that is none."""
        return self._area_index

    @property
    def charge_slot(self) -> int:
        """The command slot that plays the charge which goes off in a tick (with the kind `c4` on)."""
        return self._static_slots - 1

    def _landing_arrays(self, batch: JaxBatch) -> None:
        """The players' throw table on the device: where a throw from an area to an area ends, whether the scripted
        thrower can make it, and the ticks from the press to the release and to the blast (the cook is the thrower's,
        so a grenade goes off as it lands)."""
        standing = self.tables.landing
        if standing is None:
            raise SimCoreError("policy throws need the tables' landing table (`explosives.build_tables`)")
        # The first axis is the thrower's stance: standing, then prone. Tables with no prone part refuse prone throws.
        prone = self.tables.landing_prone
        nobody = standing._replace(valid=np.zeros_like(standing.valid), through=no_panes())
        lying = nobody if prone is None else prone

        targets = self.tables.targets
        areas = len(batch.geometry.ids)
        if targets is None:
            column_of = np.arange(areas)
        else:
            # An area with no column of its own reads one more column, where no throw is possible.
            column_of = np.full(areas, len(targets))
            column_of[targets] = np.arange(len(targets))

        group = map_group(batch.hull_field)

        def both(name: str, read: Any, dtype: Any) -> Any:
            field = batch.hull_field
            if group is not None and field is not None and group.joins_throws(field, self.tables):
                key = (name, batch.bucket, "throws")
                return group.throw_tables(field, key, lambda t: _both_stances(batch, t, read, dtype))
            # Batches side by side on one map hold one copy of its table.
            stances = [t for t in (standing, prone) if t is not None]
            sources = [a for t in stances for a in (t.valid, t.landing, t.air, t.cook, t.flight)]
            key = (name, batch.size(areas), targets is None, prone is None)
            return shared_arrays(sources, key, lambda: jnp.asarray(_both_stances(batch, self.tables, read, dtype)))

        self._land_target = jnp.asarray(
            batch.padded(column_of, 0 if targets is None else len(targets), (0,)), jnp.int32
        )

        def press(t: Any) -> Any:
            return press_seconds(np.arange(len(ENTITIES)), np.zeros(len(ENTITIES), np.int64), t.cook)

        self._land_valid = both("valid", lambda t: t.valid, bool)
        self._throw_reach: dict[int, np.ndarray[Any, Any]] = {}
        self._land_point = both("landing", lambda t: t.landing, jnp.float32)
        self._land_gravity = jnp.asarray(GRAVITIES, jnp.float32)
        self._land_shape = jnp.asarray(SHAPES, jnp.int32)
        self._land_air = both("air", lambda t: t.air, jnp.float32)
        self._land_release = both("release", lambda t: np.round(press(t) / TICK), jnp.int32)
        self._land_blast = both("blast", lambda t: np.round((press(t) + t.flight) / TICK), jnp.int32)
        # The column of each kind; a launcher round does not read the table.
        names = list(ENTITIES)
        column = {**{k: names.index(k) for k in names}, "fire": names.index("molotov"), "launcher": 0}
        self._land_kind = jnp.asarray([column[k] for k in self.kinds], jnp.int32)
        rows = np.asarray([column[k] for k in self.kinds])
        self._fall = jnp.asarray(np.asarray(GRAVITIES)[rows.astype(np.int64)], jnp.float32)
        self._throw_speeds = jnp.asarray(np.stack([throw_speeds(rows, prone) for prone in (False, True)]), jnp.float32)
        self._through_arrays(batch, standing, lying)

    def _through_arrays(self, batch: JaxBatch, standing: Any, lying: Any) -> None:
        """The throws that fly into panes (`grenadetable.Through`) on the device; None where nothing on the map breaks
        or no throw meets a pane. `_through_row` gives the row of an entry of the landing table (-1: none)."""
        self._through_row, self._through, self.window_throws = None, None, None
        stances = [t.through for t in (standing, lying)]
        count = sum(len(t.here) for t in stances)
        if batch._breaking is None or not (count or self._others_throw_through(batch)):
            return
        joined = {k: np.concatenate([getattr(t, k) for t in stances]) for k in stances[0]._fields}
        stance = np.repeat([0, 1], [len(t.here) for t in stances])
        panes = breakage.rows_at(batch._breaking, joined["panes"])
        # A pane that nothing breaks is always whole: its throws have the landings of the table alone.
        breaks = ((panes >= 0) | np.isnan(joined["panes"][..., 0])).all(axis=-1)
        size = batch.size(count) if batch.bucket is not None else max(count, 1)

        def rows_of_entries() -> Any:
            row = np.full(shape_of(self._land_valid), -1, np.int32)
            at = tuple(a[breaks] for a in (stance, joined["here"], joined["there"], joined["kind"]))
            row[at] = np.flatnonzero(breaks)
            return jnp.asarray(row)

        def column(values: Any, dtype: Any) -> Any:
            values = np.asarray(values)
            return jnp.asarray(np.pad(values, [(0, size - count), *[(0, 0)] * (values.ndim - 1)]), dtype)

        press = press_seconds(joined["kind"], np.zeros(count, np.int64), joined["cook"])
        # As large as the landing table, so batches on one map hold one copy.
        sources = [batch._breaking.health, *(t.here for t in stances)]
        self._through_row = shared_arrays(sources, ("through", shape_of(self._land_valid)), rows_of_entries)
        self._through = {
            "point": column(joined["landing"], jnp.float32),
            "past": column(joined["past"], jnp.float32),
            "past_ticks": column(np.round(joined["past_seconds"] / TICK), jnp.int32),
            "past_valid": column(joined["past_valid"], jnp.bool_),
            "air": column(joined["air"], jnp.float32),
            "release": column(np.round(press / TICK), jnp.int32),
            "blast": column(np.round((press + joined["flight"]) / TICK), jnp.int32),
            "panes": column(panes, jnp.int32),
            "after": column(np.nan_to_num(joined["after"], nan=np.inf), jnp.float32),
            "first": column(np.nan_to_num(joined["panes"][:, 0]), jnp.float32),
        }
        upright = breaks & (stance == 0)
        if upright.any():
            self.window_throws = self._windows(standing, {k: v[upright] for k, v in joined.items()}, panes[upright])

    def _others_throw_through(self, batch: JaxBatch) -> bool:
        """Whether a map that shares programs with this one has throws into panes: then this one has an empty table."""
        group = map_group(batch.hull_field)
        if group is None or batch.hull_field is None or not group.joins_throws(batch.hull_field, self.tables):
            return False
        held = [t for tables in group.throws for t in (tables.landing, tables.landing_prone) if t is not None]
        return any(len(t.through.here) for t in held)

    def _windows(self, standing: Any, rows: dict[str, Any], panes: Any) -> tuple[Any, Any, Any] | None:
        """The pairs of areas that a standing thrower reaches only when some panes are gone: the thrower's area, the
        target's, and the panes (W x D). As in the throw matrix, every grenade must get there."""
        assert self._through is not None
        closed = ~standing.valid[rows["here"], rows["there"]][:, :CHARGE].all(axis=1) & (rows["kind"] < CHARGE)
        pairs, of = np.unique(np.stack([rows["here"], rows["there"]])[:, closed], axis=1, return_inverse=True)
        if pairs.shape[1] == 0:
            return None
        there = standing.valid[pairs[0], pairs[1]][:, :CHARGE].copy()
        there[of, rows["kind"][closed]] = True
        needs = np.zeros((pairs.shape[1], int(panes.max()) + 1), np.bool_)
        for column in panes[closed].T:
            needs[of[column >= 0], column[column >= 0]] = True
        every = there.all(axis=1)
        target = pairs[1] if self.tables.targets is None else np.asarray(self.tables.targets)[pairs[1]]
        return (pairs[0][every], target[every], needs[every]) if every.any() else None

    def item_values(self, kinds: Any, items: Any) -> ItemValues:
        """What the thrown items of the rows `items` (`thrown.thrown_names`, -1: the values of the kind) of the kinds
        `kinds` do, on the device. The hook plays by these rows, and an observation can read the same ones."""
        row = self._profile(kinds, items)
        return ItemValues(
            self._damage[row],
            self._radius[row],
            self._penetration[row],
            self._fuse[row],
            self._contact_of(items),
            # No thrown item that is modelled has an arming delay (`thrown.check`).
            jnp.zeros(row.shape, jnp.int32),
            self._throw_speeds[:, kinds],
        )

    def _contact_of(self, items: Any) -> Any:
        """Which of `items` (-1: none) are frags that go off at their first contact."""
        return self._item_contact[items]

    def _profile(self, kinds: Any, items: Any) -> Any:
        """The row of the value tables for a slot of `kinds` with the item `items` (-1: the kind's own)."""
        return jnp.where(items >= 0, len(self.kinds) + 1 + items, kinds)

    def _contact_entry(self, entry: Any, impact: Any) -> Any:
        """`entry` of the landing table, for a grenade that goes off at its first contact (`impact`) in the column that
        holds its flight."""
        return (*entry[:3], jnp.where(impact, _CONTACT_COLUMN, entry[3]))

    def _bot_times(self, agent: Any, kind: Any, of: Any, impact: Any, under: Any = False) -> tuple[Any, Any, Any]:
        """For a throw of `agent`: the ticks by which its fuse starts earlier than an attacker's, its shortest press to
        release, and an attacker's. `of` is its row of the value tables."""
        under = jnp.asarray(under, jnp.bool_)
        way = under.astype(jnp.int32)
        bot = self._bot[agent].astype(jnp.int32)
        usual = self._kind_release[kind, way]
        shortest = self._item_release[of, bot, self._stock[agent].astype(jnp.int32), way]
        # A fuse that the pin starts has the item's own time; any other starts at the release.
        own = self._fuse_start[kind, 0] - self._item_fuse[of, bot]
        earlier = jnp.where(self._from_pin[kind] & ~impact & ~under, own, usual - shortest)
        return earlier, shortest, usual

    def _airborne(self, of: Any, impact: Any, seconds: Any) -> Any:
        """The ticks from the release to the blast of a grenade that lands after `seconds`, when its fuse starts at the
        release: its fuse, or the flight for one that goes off at its first contact."""
        flight = jnp.maximum(jnp.round(jnp.nan_to_num(seconds) / TICK).astype(jnp.int32), 1)
        return jnp.where((self._fuse[of] > 0) & ~impact, self._fuse[of], flight)

    @staticmethod
    def _held(release: Any, times: tuple[Any, Any, Any]) -> Any:
        """`release`, the ticks from the press in the landing table, for a throw with `times` (`_bot_times`): a cooked
        grenade leaves as much earlier as its fuse starts, and none sooner than the thrower can release."""
        earlier, shortest, usual = times
        cooked = jnp.maximum(release - earlier, shortest)
        return jnp.where(release > usual, cooked, jnp.where(shortest != usual, shortest, release))

    def _entry(
        self, batch: JaxBatch, core: State, entry: Any, times: tuple[Any, Any, Any], impact: Any = False
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """The landing table at `entry` as the panes of the round are now: whether there is a throw, its landing point,
        the seconds to the first touch, the ticks to the release and to the blast, and its row of `_through` while it
        meets a whole pane (-1: none). `impact` marks the frags that go off at their first contact, whose `entry` is of
        `_contact_entry`."""
        shift = jnp.where(impact, _CONTACT_SHIFT, 0)

        def timed(release: Any, blast: Any) -> tuple[Any, Any]:
            release = release - shift
            return self._held(release, times), blast - shift - times[0]

        own = (
            self._land_valid[entry],
            self._land_point[entry],
            self._land_air[entry],
            *timed(self._land_release[entry], self._land_blast[entry]),
        )
        if self._through is None or self._through_row is None:
            return *own, jnp.full(own[0].shape, -1, jnp.int32)
        row = self._through_row[entry]
        panes = self._through["panes"][jnp.maximum(row, 0)]
        # A throw through a door that slides was worked out with the door gone: it needs the door fully up.
        lift = breakage.opening(batch._breaking, 0, core["breaking_taken"])
        full = batch._breaking.slide[0, :, 2]
        gone = jnp.where(full > 0.0, lift >= full, lift > 0.0)
        opened = (row >= 0) & ((panes < 0) | gone[jnp.maximum(panes, 0)]).all(axis=-1)
        free = [self._through[k][jnp.maximum(row, 0)] for k in ("point", "air", "release", "blast")]
        free[2], free[3] = timed(free[2], free[3])
        point, air, release, blast = (
            jnp.where(opened.reshape(opened.shape + (1,) * (a.ndim - opened.ndim)), a, b)
            for a, b in zip(free, own[1:], strict=True)
        )
        # A frag that goes off at its first contact flies on behind a whole pane.
        first = jnp.maximum(row, 0)
        beyond = impact & (row >= 0) & ~opened
        point = jnp.where(jnp.asarray(beyond)[..., None], self._through["past"][first], point)
        blast = jnp.where(beyond, release + self._through["past_ticks"][first], blast)
        valid = jnp.where(beyond, self._through["past_valid"][first], own[0])
        return valid | opened, point, air, release, blast, jnp.where(opened, -1, row)

    def _shift(self, batch: JaxBatch, point: Any, area: Any, shift: Any) -> tuple[Any, Any]:
        """Where a landing `point` over `area` ends when the grenade is carried `shift` (x, y) further, and the area
        there: it stops at the last of `SHIFT_STEPS` points before a wall. It keeps its height over the floor."""
        rects, heights, grid = self._floor
        shares = jnp.linspace(0.0, 1.0, SHIFT_STEPS + 1)
        flat = point[None, :2] + shares[:, None] * shift[None]
        points = jnp.concatenate([flat, jnp.broadcast_to(point[2], (SHIFT_STEPS + 1, 1))], axis=1)
        where, covered, under = area_under(jnp, points, rects, heights, grid)
        if batch._hull_grid is None:
            source = jnp.where(covered[0], where[0], area)
            clear = covered & (self._sight[source, where] | (where == source))
        else:
            # What stops a grenade on the way: walls, glass and fences, at the height of the eyes as in the table.
            up = jnp.asarray([0.0, 0.0, EYE_HEIGHT])
            clear = covered & blast_lines(batch._hull_grid, batch._solid_grid, point + up, points + up, SHIFT_REACH)
        # The last point of the clear run from the start; a start over no area does not move.
        last = jnp.maximum(jnp.cumprod(clear.astype(jnp.int32)).sum() - 1, 0)
        moved = jnp.concatenate([flat[last], (point[2] + under[last] - under[0])[None]])
        return jnp.where(last > 0, moved, point), jnp.where(last > 0, where[last], area)

    def _leave(  # noqa: PLR0917
        self,
        batch: JaxBatch,
        own: State,
        core: State,
        leaves: Any,
        lying: Any,
        blast_tick: Any,
        tick: Any,
        velocity: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """For the command slots whose grenade leaves the hand now (`leaves`): whether the thrower has a throw at the
        target from where they are now, and for all slots the landing points, the seconds to the first touch, the
        ticks of the blasts and the panes on the way (`_entry`), those throws read again. The aim leads for the
        thrower's `velocity`, as `grenadeenv.aimed` does, so the grenade still lands at the target. The fuse runs on,
        so a grenade that would land after its end goes off on the way there."""
        thrower, kind = own["command_agent"], own["command_kind"]
        where = core["area_index"][thrower]
        entry = (lying[thrower], where, self._land_target[jnp.maximum(own["command_target"], 0)], self._land_kind[kind])
        impact = self._contact_of(own["land_item"]) if "land_item" in own else jnp.zeros(kind.shape, jnp.bool_)
        of = self._profile(kind, own["land_item"]) if "land_item" in own else kind
        times = self._bot_times(thrower, kind, of, impact)
        valid, lands, still, release, blast, row = self._entry(
            batch, core, self._contact_entry(entry, impact), times, impact
        )
        flight = jnp.maximum(blast - release, 1)
        if "command_at" in own:
            # A point that the thrower chose, by the arc that it tested.
            at = own["command_at"]
            chosen = jnp.isfinite(at).all(axis=-1)
            valid, row = valid | chosen, jnp.where(chosen, -1, row)
            lands = jnp.where(chosen[:, None], at[:, :3], lands)
            still = jnp.where(chosen, at[:, 3], still)
            flight = jnp.where(chosen, self._airborne(of, impact, at[:, 3]), flight)
        again = leaves & valid
        # On a low arc the time in the air goes with the distance of the point aimed at. A high arc keeps its time.
        way = lands[:, :2] - core["positions"][thrower, :2]
        far = jnp.maximum(jnp.linalg.norm(way, axis=-1), 1.0)
        speed = self._throw_speeds[lying[thrower], kind]
        low = far >= math.sqrt(0.5) * speed * still
        air = still
        for _ in range(LEAD_PASSES):
            share = jnp.linalg.norm(way - velocity[thrower] * air[:, None], axis=-1) / far
            air = jnp.where(low, still * share, still)
        flight = jnp.maximum(flight + jnp.round((air - still) / TICK).astype(flight.dtype), 1)
        blast_tick = jnp.where(again & ~(self._from_pin[kind] & ~impact), tick + flight, blast_tick)
        air = jnp.where(again, air, own["land_air"])
        left = (blast_tick - tick) * TICK
        share = jnp.where(left + TICK < air, left / jnp.maximum(air, TICK), 1.0)[:, None]
        hand = core["positions"][thrower] + jnp.asarray([0.0, 0.0, EYE_HEIGHT])
        point = jnp.where(again[:, None], hand + (lands - hand) * share, own["land_point"])
        return again, point.astype(own["land_point"].dtype), air, blast_tick, jnp.where(again, row, own["land_row"])

    def _carry(  # noqa: PLR0917 - the pieces of one call
        self, batch: JaxBatch, leaves: Any, points: Any, targets: Any, carried: Any, chosen: Any
    ) -> tuple[Any, Any]:
        """The landing points and areas of all command slots after the grenades of the slots `leaves` left the hand,
        each `carried` (x, y) by its thrower. The slots `chosen` landed at a point of the thrower's choice: they fall to
        the floor under it, in its area. It shifts one grenade a pass: most ticks have none, so they cost none."""

        def shift(loop: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            left, points, targets = loop
            i = jnp.argmax(left)
            start, over = points[i], targets[i]
            if chosen is not None:
                area, covered, under = area_under(jnp, start[None], *self._floor)
                falls = chosen[i] & covered[0]
                start = jnp.where(falls, start.at[2].set(under[0] + LAND_HEIGHT), start)
                over = jnp.where(falls, area[0], over)
            point, where = self._shift(batch, start, over, carried[i])
            return left.at[i].set(False), points.at[i].set(point), targets.at[i].set(where.astype(targets.dtype))

        _, points, targets = jax.lax.while_loop(lambda loop: loop[0].any(), shift, (leaves, points, targets))
        return points, targets

    def trace_key(self) -> Hashable:
        return (
            self.features,
            tuple(sorted(self.fire_values.items())),
            self.smoke_radius,
            # The sight compiles the life in (`JaxBatch.smoke_life_ticks`), so two lives never share a loop.
            self.smoke_seconds,
            self.dust,
            self.policy_throws,
            self.charge_hold,
            self.uncooked,
            self.view_turns,
            self.record_victims,
            self.record_damage,
            self.launcher_spread,
            self.round,
            self.touches,
            self.holds,
            getattr(self, "_with_items", False),
            self._items,
            self._item_kinds,
            self.line_reach(),
            self.has_cache,
            getattr(self, "_through", None) is None,
            self.bots_flee,
            # The slots of the commands that the batch was built with; the players' slots follow them.
            *((self._static_slots,) if self.policy_throws else ()),
            # Where the places of the dust begin among those of the smoke.
            getattr(self, "_dust_first", None),
        )

    def line_reach(self) -> float:
        """The longest line from an explosion to an eye that can matter: the largest radius in play."""
        radii = [r for r, on in zip(self.radius, self.features.enabled(), strict=True) if on]
        on = dict(zip(self.kinds, self.features.enabled(), strict=True))
        radii += [v.radius for v, kind in zip(self._items, self._item_kinds, strict=True) if on.get(kind, False)]
        fires = [v.radius for v in self.fire_values.values()]
        if self.features.fire:
            fires += [v.area[3] for v in self._items]
        flashes = [
            FLASH_RADIUS,
            *(v.radius for v, k in zip(self._items, self._item_kinds, strict=True) if k == "flash"),
        ]
        return max(*radii, *fires, max(flashes) if self.features.flash else 0.0, 1.0)

    def _trigger(self, batch: JaxBatch, core: State, own: State, lost: Any, tick: Any) -> tuple[State, Any]:
        """The players' charges before this tick's blasts: those of the dead are gone, a trigger that is asked for is
        taken in hand, and the first charge whose fuse ends goes into the slot of the charges. Returns the hook state
        and which players press the trigger for a new charge (their hands are then busy until the press)."""
        agents = lost.shape[0]
        # A player's last charge is in the first column, so the one before it moves up when that one is gone.
        up = (own["charge_state"][:agents] == NO_CHARGE) & (own["charge_state"][agents:] != NO_CHARGE)
        own = {**own, **_next_charge({k: own[k] for k in CHARGE_KEYS}, up)}
        lost, alive = jnp.tile(lost, CHARGES), jnp.tile(core["alive"], CHARGES)
        state, when = own["charge_state"], own["charge_tick"]
        items = jnp.tile(core["kit_items"][:, C4, 0], CHARGES) if "charge_item" in own else None
        of = jnp.full(state.shape, C4) if items is None else self._profile(C4, items)
        fuse = self._fuse[of]
        # The fuse runs from the press on, and from then on the owner's death does not matter.
        pressed = (state == SET_OFF) & (tick > when - fuse)
        orphaned = lost & ~pressed & (state != NO_CHARGE) & (state != OWNERLESS)
        # With no charge out, the tick says from when on the next one can be used (`_plant_and_take_back`).
        when = jnp.where(lost & (state == NO_CHARGE), tick, when)
        # The death was in the tick before this one.
        when = jnp.where(orphaned, tick - 1 + round(OWNERLESS_SECONDS / TICK), when)
        state = jnp.where(orphaned, OWNERLESS, state)
        state = jnp.where((state == OWNERLESS) & (when <= tick), NO_CHARGE, state)
        asked = core.get("detonate_request")
        live = ~core["round_over"]
        pulls = jnp.zeros_like(lost) if asked is None else live & jnp.tile(asked, CHARGES) & alive & (state == LYING)
        if self.charge_hold:
            # The trigger waits while the blast would reach its owner. Who is asked casts the line, and nobody else.
            at, mine = own["charge_at"], jnp.arange(lost.shape[0])
            owner = mine % agents
            kinds = jnp.full(lost.shape, C4)
            reached = self._shares(batch, pulls, at, kinds, own["charge_area"], core, {}, of)[mine, owner] > 0.0
            near = jnp.linalg.norm(batch._eyes(core)[owner] - at - self._rise[C4], axis=-1) < self._radius[of]
            pulls = pulls & ~jnp.tile((reached & near).reshape(CHARGES, agents).any(axis=0), CHARGES)
        # Until the trigger is ready after the throw the player still has it in hand; later the gun is in hand again.
        # One press sets off all charges of the player.
        ready = jnp.tile(jnp.where(state == LYING, when, 0).reshape(CHARGES, agents).max(axis=0), CHARGES)
        press = jnp.where(tick < ready, ready, tick + TRIGGER_DRAW_TICKS)
        state, when = jnp.where(pulls, SET_OFF, state), jnp.where(pulls, press + fuse, when).astype(when.dtype)
        due = live & ((state == SET_OFF) | (state == HIT)) & (when <= tick)
        first, slot = jnp.argmax(due), self.charge_slot
        goes, owner = due.any(), first % agents
        centre, source = own["charge_at"][first] + self._rise[C4], own["charge_area"][first]
        near_order = self._order_near(batch, core, goes, centre, source, own["charge_order"][owner])
        out = {
            **own,
            "charge_state": state.at[first].set(jnp.where(goes, NO_CHARGE, state[first])),
            "charge_tick": when,
            # What a utility order for a charge counts (`utilityorder`).
            "charge_blast_tick": own["charge_blast_tick"]
            .at[owner]
            .set(jnp.where(goes, tick, own["charge_blast_tick"][owner])),
            "charge_near": own["charge_near"].at[owner].set(jnp.where(goes, near_order, own["charge_near"][owner])),
        }
        fill = {
            "command_agent": owner,
            "command_kind": C4,
            "command_target": own["charge_area"][first],
            "command_state": PENDING,
            "blast_tick": tick,
            "land_point": own["charge_at"][first],
        }
        if items is not None:
            out["charge_item"] = items.astype(own["charge_item"].dtype)
            fill["land_item"] = items[first]
        for name, value in fill.items():
            out[name] = own[name].at[slot].set(jnp.where(goes, value, own[name][slot]))
        return out, pulls[:agents]

    def _surfaces(self, batch: JaxBatch, core: State, eyes: Any, ways: Any) -> tuple[Any, Any, Any, Any]:
        """Where the ray from each eye (A x 3) along each of its `ways` (A x W x 3, unit) meets a surface that a charge
        sticks to, within `PLANT_REACH`: whether it does and how far away the last open place before it is (A x W),
        whether the surface is a weapon cache, and the row of the breakable that it is (-1: none).

        A surface is a solid box of the sight field (walls, floors, ceilings, solid props), at any slope, and whatever
        breaks and is still whole, a pane too."""
        steps = jnp.arange(1, round(PLANT_REACH / PLANT_STEP) + 1, dtype=jnp.float32) * PLANT_STEP
        far, pane = jnp.full(ways.shape[:-1], jnp.inf, jnp.float32), jnp.full(ways.shape[:-1], -1, jnp.int32)
        points = eyes[:, None, None] + ways[:, :, None] * steps[:, None]
        table, broken = batch._breaking, jnp.zeros(points.shape[:-1], jnp.bool_)
        if table is not None:
            whole, which, broken = jax.vmap(
                lambda eye, own, at: breakage.surfaces(table, 0, core["breaking_taken"], eye, own, at, PLANT_REACH)
            )(eyes, ways, points)
        if batch._sight_grid is not None:
            solid = _boxes_solid(batch._sight_grid, points) & ~broken
            far = jnp.where(solid.any(axis=-1), steps[jnp.argmax(solid, axis=-1)] - PLANT_STEP, jnp.inf)
        if table is not None:
            # A board fills the boxes of the sight field that it touches, so it can begin a box before its own face.
            on = whole <= far + 2.0 * breakage.CELL
            pane, far = jnp.where(jnp.isfinite(whole) & on, which, -1), jnp.minimum(far, whole)
        box = jnp.zeros(far.shape, jnp.bool_)
        if self.has_cache:
            low, high = (self._cache_at + jnp.asarray(corner) for corner in CACHE_BOX)
            met, enter = jax.vmap(lambda eye, own: jax.vmap(lambda way: ray_box(low, high, eye, way))(own))(eyes, ways)
            cache = jnp.where(met & self._is_cache & (enter <= PLANT_REACH), enter, jnp.inf).min(axis=-1)
            box = cache < far
            pane, far = jnp.where(box, -1, pane), jnp.minimum(far, cache)
        return jnp.isfinite(far), far, box, pane

    def _plant_and_take_back(  # noqa: PLR0915
        self, batch: JaxBatch, core: State, own: State, charge: State, *, count: Any, tick: Any
    ) -> tuple[State, State, State, Any, Any]:
        """The players who hold the plant button down, and those who press use on their lying charge. Returns the hook
        state, the core, the charges, the counts and until when (seconds) planting keeps the hands (NaN: not).

        Static read of `CINSRemoteBase`: a C4 (not an IED, so only the attackers) sticks where the view meets a surface
        within `PLANT_REACH`, `PLANT_SECONDS` after the press; the button has to stay down and the surface in view, else
        the player keeps the charge. Static read of `CGrenadeRemoteBase::Use`: the owner takes a charge that is not set
        off back into the kit at once."""
        eyes, area, agents = batch._eyes(core), core["area_index"], jnp.arange(count.shape[0])
        live = core["alive"] & ~core["round_over"]
        if batch._breaking is not None:
            gone = breakage.drops(batch._breaking, 0, core["breaking_taken"], charge["charge_pane"])
            charge = {**charge, "charge_state": jnp.where(gone, NO_CHARGE, charge["charge_state"])}
            charge["charge_pane"] = jnp.where(gone, -1, charge["charge_pane"])
        slot = self._static_slots + agents
        idle = (own["command_state"][slot] != PENDING) & (own["command_state"][slot] != WAITING)
        idle = idle | (own["command_tick"][slot] < 0)
        ready = _can_lay(charge, tick)
        # With the eyes under water or the weapon down nobody plants (`_take_requests`).
        able = live & self._may_attack(core) & self._plants & (count[:, C4] > 0) & ready & idle

        view = core.get("view")
        angles = jnp.radians(jnp.full((agents.shape[0], 2), jnp.nan) if view is None else view)
        seen = jnp.isfinite(angles).all(axis=-1)
        yaw, pitch = jnp.nan_to_num(angles).T
        looks = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
        ways = jnp.broadcast_to(jnp.asarray(PLANT_WAYS), (agents.shape[0], *PLANT_WAYS.shape))
        if self.has_cache:
            # Straight at the box of the nearest cache too.
            low, high = (self._cache_at + jnp.asarray(corner) for corner in CACHE_BOX)
            near = jnp.clip(eyes[:, None], low + 2.0, high - 2.0) - eyes[:, None]
            gaps = jnp.where(self._is_cache, jnp.linalg.norm(near, axis=-1), jnp.inf)
            nearest = near[agents, jnp.argmin(gaps, axis=-1)]
            straight = nearest / jnp.maximum(jnp.linalg.norm(nearest, axis=-1, keepdims=True), 1e-6)
            ways = jnp.concatenate([ways, straight[:, None]], axis=1)
        meets, far, box, panes = self._surfaces(batch, core, eyes, jnp.concatenate([looks[:, None], ways], axis=1))
        # The surface that the player picks: the cache before all others, else the one nearest to its view.
        turn = (ways * looks[:, None]).sum(axis=-1) + 4.0 * box[:, 1:]
        turn = jnp.where(meets[:, 1:] & (far[:, 1:] <= PLANT_PICK), turn, -jnp.inf)
        best = 1 + jnp.argmax(turn, axis=-1)
        picks = jnp.isfinite(turn).any(axis=-1)
        # Where no motor turns a view (a bot with no level 0), the player looks at what it picked.
        way = jnp.where(seen, 0, best)
        lines = jnp.concatenate([looks[:, None], ways], axis=1)
        points = eyes[:, None] + lines * jnp.where(meets, far, 0.0)[..., None]
        holds = able & core["plant_request"] & meets[agents, way] & (seen | picks)
        started = jnp.where(holds, jnp.where(own["plant_start"] < 0, tick, own["plant_start"]), -1)
        sticks = holds & (tick - started >= PLANT_TICKS)
        # A blast starts over the point where a grenade lies; this one's origin is on the surface.
        stuck = points[agents, way] - jnp.asarray([0.0, 0.0, REST_HEIGHT])

        lies = charge["charge_state"] == LYING
        origin = charge["charge_at"] + jnp.asarray([0.0, 0.0, REST_HEIGHT])
        own_eyes = jnp.tile(eyes, (CHARGES, 1))
        toward = origin - own_eyes
        toward = toward / jnp.maximum(jnp.linalg.norm(toward, axis=-1, keepdims=True), 1e-6)
        looks = jnp.where(jnp.tile(seen, CHARGES)[:, None], jnp.tile(looks, (CHARGES, 1)), toward)
        found = jax.vmap(lambda eye, look, at: finds_own(batch._hull_grid, eye, look, at, CHARGE_BOX))(
            own_eyes, looks, origin
        )
        # One use takes one charge.
        takes = jnp.tile(live & core["take_back_request"], CHARGES) & lies & found
        takes = takes.at[agents.shape[0] :].set(takes[agents.shape[0] :] & ~takes[: agents.shape[0]])
        taken = takes.reshape(CHARGES, -1).any(axis=0)
        # With the trigger still in hand it is put away and the charge drawn; with a gun in hand nothing waits.
        of = self._profile(C4, own["charge_item"]) if "charge_item" in own else C4
        next_use = jnp.where(charge["charge_tick"] > tick, tick + self._charge_times[of, 2], tick)
        count = count.at[:, C4].add(taken.astype(count.dtype) - sticks.astype(count.dtype))
        charge = {
            **charge,
            "charge_state": jnp.where(takes, NO_CHARGE, charge["charge_state"]),
            "charge_tick": jnp.where(takes, next_use, charge["charge_tick"]),
        }
        laid = {"charge_state": LYING, "charge_tick": tick + PLANT_READY_TICKS, "charge_at": stuck, "charge_area": area}
        laid["charge_pane"] = panes[agents, way]
        charge = _lay(charge, sticks, laid)
        # The player's own command slot says what it laid last, where and when, as after a throw (`utilityorder`).
        own, fill = (
            dict(own),
            {
                "command_kind": C4,
                "command_target": area,
                "command_tick": started,
                "command_state": GONE_OFF,
                "blast_tick": tick,
            },
        )
        for name, value in fill.items():
            own[name] = own[name].at[slot].set(jnp.where(sticks, value, own[name][slot]))
        busy = jnp.where(holds, (started + PLANT_TICKS).astype(jnp.float32) * TICK, jnp.nan)
        busy = jnp.where((own["plant_start"] >= 0) & ~holds, jnp.asarray(tick, jnp.float32) * TICK, busy)
        own["plant_start"] = jnp.where(sticks, -1, started)
        lies = charge["charge_state"][: agents.shape[0]] == LYING
        core = {
            **core,
            "can_plant": able & ~sticks & picks,
            "plant_point": jnp.where(picks[:, None], points[agents, best], 0.0),
            "charge_lies": lies,
            "charge_point": charge["charge_at"][: agents.shape[0]] + jnp.asarray([0.0, 0.0, REST_HEIGHT]),
        }
        return own, core, charge, count, busy

    def _no_dangers(self, rounds: int, agents: int) -> dict[str, Any]:
        """The core state of `_dangers` with nothing on the ground; empty when no bot runs from it."""
        if not self.bots_flee:
            return {}
        rows = agents * DANGERS
        return {
            "danger_at": np.full((rounds, rows, 3), np.nan, dtype=np.float32),
            "danger_radius": np.zeros((rounds, rows), dtype=np.float32),
            "danger_open": np.zeros((rounds, agents, rows), dtype=bool),
        }

    def _rests(self, own: State, release: Any, air: Any, tick: Any) -> Any:
        """Whether each player's last grenade lies on the ground and has still to go off. `release` and `air` are the
        players' own."""
        mine = slice(self._static_slots, None)
        lies = (release >= 0) & (tick >= release + jnp.round(air / TICK).astype(release.dtype))
        if "drop_tick" in own:
            # A grenade that its holder dropped lies where they died; one that is still in the hand lies nowhere.
            lies = jnp.where(own["local"][mine], own["drop_tick"][mine] >= 0, lies)
        return lies & (own["command_state"][mine] == PENDING) & (own["blast_tick"][mine] > tick)

    def _sets_off(self, by: Any) -> Any:
        """Whose lying grenades a blast of player `by` can set off, per player: those of the enemy, its own, and those
        of its team-mates where `mp_friendlyfire_explosives` is on."""
        return (self._team != self._team[by]) | (jnp.arange(self._team.shape[0]) == by) | self._mates_set_off

    def _set_off(self, loose: State, blast_tick: Any, hurt: Any, by: Any, waits: Any) -> tuple[State, Any]:
        """The players' lying grenades after a blast of player `by` that took `hurt` from each (0: it did not reach it),
        and when each goes off: one that holds no more does so `waits` later and is `by`'s from then on.

        Static read of `CBaseDetonator::OnTakeDamage` and `Event_Killed`: the damage of several blasts adds up, and a
        grenade that is set off takes no more."""
        intact = loose["loose_left"] > 0.0
        left = jnp.where(intact, loose["loose_left"] - hurt, loose["loose_left"])
        goes = intact & (left <= 0.0)
        mine = blast_tick[self._static_slots :]
        blast_tick = blast_tick.at[self._static_slots :].set(jnp.where(goes, waits, mine).astype(mine.dtype))
        return {"loose_left": left, "loose_by": jnp.where(goes, by, loose["loose_by"]).astype(jnp.int32)}, blast_tick

    def _dangers(  # noqa: PLR0917
        self, own: State, core: State, tick: Any, points: Any, release: Any, air: Any, sources: Any
    ) -> State:
        """What lies on the ground and will hurt who is near: a row for each player's last grenade, then one for each
        charge that a player can have out. Its place (NaN for none), its damage radius, and who has a line to it
        (agents x rows, by nav area)."""
        mine = slice(self._static_slots, None)
        kind, release = own["command_kind"][mine], release[mine]
        lies, at, area = self._rests(own, release, air[mine], tick), points[mine], sources[mine]
        if "drop_tick" in own:
            dropped = own["drop_tick"][mine] >= 0
            at = jnp.where(dropped[:, None], own["drop_at"][mine], at)
            area = jnp.where(dropped, own["drop_area"][mine], area)
        of = self._profile(kind, own["land_item"][mine]) if "land_item" in own else kind
        lies &= (self._damage[of] > 0.0) & (self._radius[of] > 0.0) & (kind != LAUNCHER)
        nowhere = jnp.full_like(points[mine], jnp.nan)
        charge_at, charge_area = jnp.tile(nowhere, (CHARGES, 1)), jnp.tile(jnp.zeros_like(kind), CHARGES)
        charge_radius = jnp.zeros(charge_area.shape, jnp.float32)
        if self.features.c4:
            charge_at = jnp.where((own["charge_state"] != NO_CHARGE)[:, None], own["charge_at"], jnp.nan)
            charged = self._profile(C4, own["charge_item"]) if "charge_item" in own else C4
            charge_area = own["charge_area"]
            charge_radius += self._radius[charged]
        here, areas = core["area_index"], jnp.concatenate([area, charge_area])
        places = jnp.concatenate([jnp.where(lies[:, None], at, nowhere), charge_at])
        return {
            "danger_at": places.astype(jnp.float32),
            "danger_radius": jnp.concatenate([self._radius[of], charge_radius]).astype(jnp.float32),
            "danger_open": self._sight[here[:, None], areas] | (here[:, None] == areas[None, :]),
        }

    @staticmethod
    def _past_boards(batch: JaxBatch, core: State, field: tuple[Any, Any]) -> Callable[[Any, Any], Any]:
        # A line past a broken board is read a box higher, as `blast_lines` does, for the floor under the blast.
        table, taken, up = batch._breaking, core["breaking_taken"], jnp.asarray([0.0, 0.0, RISE])
        return lambda a, ends: jax.vmap(lambda b: breakage.past_boards(table, 0, taken, a + up, b, field))(ends)

    def _open_lines(  # noqa: PLR0917
        self, batch: JaxBatch, core: State, kind: Any, source: Any, start: Any, ends: Any, areas: Any
    ) -> tuple[Any, Any]:
        """Whether no wall stops the line of a blast of `kind` (a row of the value tables) from `start`, in the area
        `source`, to each of `ends` (N x 3, in `areas`), and whether a whole pane or board shuts it (`_shares`,
        `_order_near`)."""
        if batch._hull_grid is None:
            assert self._blast is not None
            clear = self._blast[self._blast_row[kind], source][areas]
        else:
            clear = blast_lines(batch._hull_grid, batch._blast_grid, start, ends, self._line_reach)
        shut = jnp.zeros(clear.shape, jnp.bool_)
        field = batch._blast_grid
        if batch._breaking is not None and field is not None:
            # The field holds only the glass that never breaks. What breaks stops a blast as long as it is whole.
            table, taken = batch._breaking, core["breaking_taken"]
            shut, whole = breakage.crossed(table, 0, taken, start, ends)
            clear = (clear | self._past_boards(batch, core, field)(start, ends)) & ~whole
        return clear, shut

    def kill_distance(self) -> float:
        """How far from a charge an eye may be for its blast to kill an unarmoured player with full health."""
        damage, radius = float(self._damage[C4]), float(self._radius[C4])
        return radius * (1.0 - FULL_HEALTH / damage) if damage > FULL_HEALTH else 0.0

    def _order_near(  # noqa: PLR0917
        self, batch: JaxBatch, core: State, goes: Any, centre: Any, source: Any, wanted: Any
    ) -> Any:
        """Whether the charge that explodes now (`goes`) at `centre`, in the area `source`, would kill a standing
        player in the nav area with the id `wanted`: one at the area's nearest point or at its middle, near enough
        (`kill_distance`) and with a line that the blast gets through. Only an explosion with an order casts a line."""
        row = self._area_index[jnp.clip(wanted, 0, self._area_index.shape[0] - 1)]
        known = (wanted >= 0) & (wanted < self._area_index.shape[0]) & (row >= 0)
        box = self._area_boxes[row]
        feet = jnp.stack([jnp.clip(centre, box[:3], box[3:]), self._centers[row]])
        ends = feet + jnp.asarray([0.0, 0.0, STAND_EYE_HEIGHT])
        away = jnp.linalg.norm(ends - centre, axis=-1)
        close = away <= self._kill_distance

        def cast(_: Any) -> tuple[Any, Any]:
            clear, shut = self._open_lines(batch, core, C4, source, centre, ends, jnp.stack([row, row]))
            through = (clear | (away <= self._penetration[C4])) & ~shut
            return jnp.zeros((), jnp.bool_), (close & through).any()

        off = jnp.zeros((), jnp.bool_)
        return jax.lax.while_loop(lambda loop: loop[0], cast, (goes & known & close.any(), off))[1]

    def _shares(  # noqa: PLR0915, PLR0917
        self,
        batch: JaxBatch,
        needed: Any,
        points: Any,
        kinds: Any,
        sources: Any,
        core: State,
        charge: State,
        profiles: Any = None,
        loose: tuple[Any, Any, Any] | None = None,
    ) -> Any:
        """N x A: the share of the damage of each explosion that its line to each living player's eye lets through:
        1 in the open, 0 behind a wall, less behind another player or a wall near the explosion (a flash:
        `mapgen.sim.flashlines`). `needed` marks the explosions of this tick (the others get 0) at `points` (N x 3), of
        `kinds`, in the areas `sources`. On a map with caches one column for the cache of each stage follows the players
        (0 for a stage with none), then with `loose` (which lie, from where a line to them ends, their areas) one for
        each player's grenade, and with `charge` (the hook's charges, empty without them) one column for the charge
        of each player comes last. It works on one explosion a pass: most ticks have none, so they cast no line.
        `profiles` are the rows of the value tables (`_profile`) of the first explosions; the others go by their
        kind."""
        of = kinds if profiles is None else kinds.at[: profiles.shape[0]].set(profiles)
        pierces = self._penetration[of]
        eyes, alive = batch._eyes(core), core["alive"]
        feet = jnp.concatenate([core["positions"][:, :2], core["eye_z"][:, None]], axis=-1)
        up = eyes[:, 2] - feet[:, 2]
        crouched = up < (STAND_EYE_HEIGHT + CROUCH_EYE_HEIGHT) / 2
        prone = up < (CROUCH_EYE_HEIGHT + PRONE_EYE_HEIGHT) / 2
        stand, crouch, lie = STANCE_HEIGHTS
        heights = jnp.where(prone, lie, jnp.where(crouched, crouch, stand)).astype(jnp.float32)
        area, grid = core["area_index"], batch._hull_grid
        hurts, solid = alive, alive
        if self.has_cache:
            stages = self._is_cache.shape[0]
            feet = jnp.concatenate([feet, self._cache_at])
            heights = jnp.concatenate([heights, jnp.zeros(stages, heights.dtype)])
            area = jnp.concatenate([area, self._cache_area])
            hurts = jnp.concatenate([alive, self._is_cache])
            solid = jnp.concatenate([alive, jnp.zeros(stages, jnp.bool_)])
        if loose is not None:
            lies, tops, inside = loose
            feet, area = jnp.concatenate([feet, tops]), jnp.concatenate([area, inside])
            heights = jnp.concatenate([heights, jnp.zeros(lies.shape, heights.dtype)])
            hurts, solid = jnp.concatenate([hurts, lies]), jnp.concatenate([solid, jnp.zeros_like(lies)])
        if charge:
            lies = charge["charge_state"] == LYING
            feet = jnp.concatenate([feet, charge["charge_at"]])
            heights = jnp.concatenate([heights, jnp.zeros(lies.shape, heights.dtype)])
            area = jnp.concatenate([area, charge["charge_area"]])
            hurts, solid = jnp.concatenate([hurts, lies]), jnp.concatenate([solid, jnp.zeros_like(lies)])

        def cast(loop: tuple[Any, Any]) -> tuple[Any, Any]:
            left, shares = loop
            i = jnp.argmax(left)
            start = points[i] + self._rise[kinds[i]]
            ends = jnp.concatenate([eyes, self._cache_points(start)]) if self.has_cache else eyes
            if loose is not None:
                ends = jnp.concatenate([ends, loose[1]])
            if charge:
                ends = jnp.concatenate([ends, charge["charge_at"] + self._rise[C4]])
            clear, shut = self._open_lines(batch, core, of[i], sources[i], start, ends, area)
            behind = players_on_line(start, ends, feet, heights, solid)
            near = jnp.linalg.norm(ends - start, axis=-1) <= pierces[i]
            share = jnp.where(clear & ~behind, 1.0, 1.0 - BODY_SHARE)
            share = jnp.where(hurts & (clear | near) & ~shut, share, 0.0)
            return left.at[i].set(False), shares.at[i].set(share.astype(shares.dtype))

        def flash(loop: tuple[Any, Any]) -> tuple[Any, Any]:
            left, shares = loop
            i = jnp.argmax(left)
            start, players = points[i] + self._rise[kinds[i]], alive.shape[0]
            line = (start, eyes, feet[:players], heights[:players], alive)
            if grid is None:
                assert self._blast is not None
                share = self._blast[kinds[i], sources[i]][area[:players]] & ~players_on_line(*line)
            else:
                view = batch._flash_grid
                past = None if batch._breaking is None or view is None else self._past_boards(batch, core, view)
                share = flash_shares(grid, view, *line, self._line_reach, past)
            share = jnp.where(alive, share, 0.0).astype(shares.dtype)
            return left.at[i].set(False), shares.at[i, :players].set(share)

        # The lines of a flash cost more than those of a blast, so they have a loop of their own.
        flashes = needed & (kinds == FLASH)
        shares = jnp.zeros((needed.shape[0], hurts.shape[0]), jnp.float32)
        shares = jax.lax.while_loop(lambda loop: loop[0].any(), cast, (needed & ~flashes, shares))[1]
        if self.features.flash:
            shares = jax.lax.while_loop(lambda loop: loop[0].any(), flash, (flashes, shares))[1]
        return shares

    def _breaks(  # noqa: PLR0917
        self,
        batch: JaxBatch,
        core: State,
        own: State,
        blasts: Any,
        spots: Any,
        kinds: Any,
        thrown: Any,
        tick: Any,
        of: Any,
    ) -> Any:
        """D: the damage that the breakables of the map have taken after this tick's `blasts` (N) at `spots`, and after
        the grenades in the air (`thrown`, N) flew on. A grenade does its damage to all that it touches on its arc from
        the hand to its first contact with the ground."""
        table, taken = batch._breaking, core["breaking_taken"]
        assert table is not None
        lost = jnp.zeros(taken.shape, jnp.float32)
        if batch._hull_grid is not None:
            field = (batch._hull_grid, batch._blast_grid)
            starts, radius = spots + self._rise[kinds], self._radius[of]
            lost = jax.vmap(
                lambda goes, at, r, d: breakage.blasted(table, taken, goes, at, r, d, self._line_reach, field)
            )(blasts, starts, radius, self._damage[of]).sum(axis=0)
        after = breakage.hurt(table, 0, taken, lost, "blast", values=batch.play_values)
        if not self.policy_throws:
            return after
        since = (tick - own["land_release"] - own["land_late"]).astype(jnp.float32) * TICK
        air, hand, point = own["land_air"], own["land_from"], own["land_point"]
        flies = thrown & (since >= 0.0) & (since < air)

        def at(seconds: Any) -> Any:
            left = jnp.clip(seconds, 0.0, air)
            up = 0.5 * self._fall[kinds] * left * (air - left)
            straight = hand + (point - hand) * (left / jnp.maximum(air, TICK))[:, None]
            return straight.at[:, 2].add(up)

        met = jax.vmap(lambda a, b: breakage.on_line(table, 0, a, b)[0] > 0.0)(at(since), at(since + TICK))
        hits = (met & flies[:, None]).sum(axis=0)
        if self._through is not None:
            # A throw that the table holds for a whole pane: it meets the pane at a known time, also after a contact.
            row = jnp.maximum(own["land_row"], 0)
            when, panes = self._through["after"][row], self._through["panes"][row]
            now = thrown & (own["land_row"] >= 0) & (since >= 0.0)
            meets = now[:, None] & (panes >= 0) & (when >= since[:, None]) & (when < since[:, None] + TICK)
            hits = hits.at[jnp.maximum(panes, 0)].add(meets)
        return breakage.hurt(table, 0, after, hits * breakage.GRENADE_DAMAGE, "club", values=batch.play_values)

    def _cache_points(self, start: Any, half_width: float = 0.0) -> Any:
        """S x 3: the point of the cache of each stage that an explosion at `start` is measured to: its middle, or
        `half_width` units from there on the near side."""
        flat = start[:2] - self._cache_at[:, :2]
        away = jnp.linalg.norm(flat, axis=-1, keepdims=True)
        near = self._cache_at[:, :2] + flat / jnp.maximum(away, 1e-6) * jnp.minimum(away, half_width)
        return jnp.concatenate([near, self._cache_at[:, 2:] + CACHE_MIDDLE], axis=-1)

    def _cache_loss(self, start: Any, radius: Any, damage: Any, shares: Any, half_width: float = 0.0) -> Any:
        """N x S: the health that the cache of each stage loses to each of the explosions measured from `start` (N x 3)
        of `radius` and `damage` (N), of which `shares` (N x S) reaches it, measured `half_width` units from its
        centre."""
        ends = jax.vmap(lambda one: self._cache_points(one, half_width))(start)
        away = jnp.linalg.norm(ends - start[:, None], axis=-1)
        falloff = jnp.maximum(1.0 - away / jnp.maximum(radius, 1.0)[:, None], 0.0)
        return damage[:, None] * falloff * shares

    def _cache_row(self, core: State) -> tuple[Any, Any, Any, Any]:
        """The blast of the cache that was destroyed in the last tick as one row for `_shares`: whether there is one,
        where it is, its kind and its area."""
        stage = core["cache_blast"]
        return (
            ((stage >= 0) & ~core["round_over"])[None],
            self._cache_at[stage][None],
            self._cache_kind[None],
            self._cache_area[stage][None],
        )

    def _throw_arrays(self, batch: JaxBatch, n: int) -> None:
        """Which areas a throw of each stance reaches on the device, and the column of each target area."""
        throw = np.unpackbits(self.tables.throw, axis=1, count=n).astype(bool)
        lying = np.zeros_like(throw)
        if self.tables.throw_prone is not None:
            lying = np.unpackbits(self.tables.throw_prone, axis=1, count=n).astype(bool)
        self._throw_target = jnp.arange(batch.size(n))
        if self.policy_throws and self.tables.targets is not None:
            # Only the columns of the landing table: nobody throws at another area.
            throw, lying = (np.pad(t[:, self.tables.targets], [(0, 0), (0, 1)]) for t in (throw, lying))
            self._throw_target = self._land_target
        self._throw = jnp.asarray(np.stack([batch.padded(t, False, (0, 1)) for t in (throw, lying)]))

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0912, PLR0915
        rounds, agents = batch.alive.shape
        self._with_items = "kit_items" in batch.state
        g = batch.geometry
        n = len(g.ids)
        table = self.command_table(rounds, agents, g.index)
        width = table["command_tick"].shape[1]
        if self.policy_throws:
            table = self._with_victims(self._with_policy_slots(table, agents, charges=self.features.c4), agents)
            # The point that a stock bot throws or fires its launcher at, and the seconds a grenade flies there
            # (`TeamOrders.throw_at`).
            table["command_at"] = np.full((*table["command_tick"].shape, 4), np.nan, dtype=np.float32)
            ids = g.ids.astype(np.int64)
            # Padded to the batch's bucket with -1 (no area), so regions whose nav ids end elsewhere share a shape.
            lookup = np.full(batch.size(int(ids.max()) + 1), -1, dtype=np.int32)
            for area, i in g.index.items():
                lookup[area] = i
            self._area_index = jnp.asarray(lookup)
            # The slots before those of the players; the last of them is that of the charges.
            self._static_slots = width + int(self.features.c4)
            self._landing_arrays(batch)
            shape = table["command_tick"].shape
            table["land_point"] = np.zeros((*shape, 3), dtype=np.float32)
            # The tick a player's grenade leaves the hand (-1: none under way) and the seconds it is then in the air.
            table["land_release"] = np.full(shape, -1, dtype=np.int32)
            # Where the thrower stood at the press.
            table["press_at"] = np.zeros((*shape, 2), dtype=np.float32)
            table["land_air"] = np.zeros(shape, dtype=np.float32)
            # How many ticks after it left the hand its arc starts: 0, or when it flew off a player.
            table["land_late"] = np.zeros(shape, dtype=np.int32)
            # The panes on its way (`_entry`).
            table["land_row"] = np.full(shape, -1, dtype=np.int32)
            # Where its arc starts: the eye of its thrower at that tick, or where it touched a player
            # (`mapgen.sim.directhit`).
            table["land_from"] = np.zeros((*shape, 3), dtype=np.float32)
            # What the blasts have left of what the player's grenade holds, and who set it off (-1: nobody): the
            # game takes that player for its owner from then on.
            table["loose_left"] = np.zeros((rounds, agents), dtype=np.float32)
            table["loose_by"] = np.full((rounds, agents), -1, dtype=np.int32)
            # Where each living agent stood a tick ago (NaN: dead, or no tick yet), for its velocity.
            table["stood_at"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
            table["stood_in"] = np.zeros((rounds, agents), dtype=np.int32)
            batch.state.update(self._no_dangers(rounds, agents))
        if self._with_items:
            # The item of the slot's throw or shot (`_items`); -1 for the kind's own values.
            table["land_item"] = np.full(table["command_tick"].shape, -1, dtype=np.int32)
        if self.features.c4:
            # Each player's charge: what it does, from when on the trigger can be pressed (`LYING`) or when it goes off
            # (`SET_OFF`), and where it lies.
            table["charge_state"] = np.full((rounds, CHARGES * agents), NO_CHARGE, dtype=np.int32)
            table["charge_tick"] = np.zeros((rounds, CHARGES * agents), dtype=np.int32)
            table["charge_at"] = np.zeros((rounds, CHARGES * agents, 3), dtype=np.float32)
            table["charge_area"] = np.zeros((rounds, CHARGES * agents), dtype=np.int32)
            # The breakable that it is planted on (its row in `breakage.Breakables`; -1: none).
            table["charge_pane"] = np.full((rounds, CHARGES * agents), -1, dtype=np.int32)
            if "kit_items" in batch.state:
                table["charge_item"] = np.full((rounds, CHARGES * agents), -1, dtype=np.int32)
            # The nav area that the player's order names for a charge (its id, -1: none), and of the player's last
            # charge that exploded the tick (-1: none yet) and whether that was near the ordered area (`utilityorder`).
            table["charge_order"] = np.full((rounds, agents), -1, dtype=np.int32)
            table["charge_blast_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
            table["charge_near"] = np.zeros((rounds, agents), dtype=np.bool_)
            # The tick at which the player pressed the plant button (-1: it is up).
            table["plant_start"] = np.full((rounds, agents), -1, dtype=np.int32)
            for name in ("detonate_request", "plant_request", "take_back_request", "can_plant", "charge_lies"):
                batch.state[name] = np.zeros((rounds, agents), dtype=bool)
            for name in ("plant_point", "charge_point"):
                batch.state[name] = np.zeros((rounds, agents, 3), dtype=np.float32)
        f = jnp.float32
        self._enabled = jnp.asarray(self.features.enabled())
        # The rows by kind, then that of the cache, then one for each item (`_profile`).
        items, of_kind = self._items, self._item_kinds
        # The flash of each row: its radius, its seconds and its hold.
        flashes = [USUAL_FLASH] * (len(self.kinds) + 1) + [
            (v.radius, v.flash_seconds / FLASH_SECONDS_SHARE, v.damage) if k == "flash" else USUAL_FLASH
            for v, k in zip(items, of_kind, strict=True)
        ]
        self._flash = tuple(jnp.asarray(column, jnp.float32) for column in zip(*flashes, strict=True))
        delays = [FLASH_DELAY] * (len(self.kinds) + 1) + [
            v.flash_delay if k == "flash" else FLASH_DELAY for v, k in zip(items, of_kind, strict=True)
        ]
        self._flash_delay = jnp.asarray(delays, jnp.float32)
        fuses = [*self.fuse, 0.0, *(v.fuse for v in items)]
        self._fuse = jnp.asarray([ticks(s) for s in fuses], jnp.int32)
        # The kind whose effect each row has, whether that kind is on, and whether its blast deafens. The theater turns
        # the deafening of the two fire grenades off.
        on = dict(zip(self.kinds, self.features.enabled(), strict=True))
        acts = [ALL_KINDS.index(k) for k in (*self.kinds, "launcher", *self._item_acts)]
        self._acts = jnp.asarray(acts, jnp.int32)
        self._acts_on = jnp.asarray([on.get(ALL_KINDS[a], False) for a in acts], jnp.bool_)
        deaf = [ALL_KINDS[a] not in FIRE_KINDS for a in acts[: len(acts) - len(KIT_LAUNCHERS)]]
        self._deafens = jnp.asarray([*deaf, *(deafens(load_table()[n]) for n in KIT_LAUNCHERS)], jnp.bool_)
        # A dropped grenade runs its fuse; one with no fuse breaks when it reaches the ground.
        self._drop_fuse = jnp.asarray([ticks(s if s > 0.0 else DROP_SECONDS) for s in fuses], jnp.int32)
        self._damage = jnp.asarray([*self.damage, 0.0, *(v.damage for v in items)], f)
        self._radius = jnp.asarray([*self.radius, 0.0, *(v.radius for v in items)], f)
        contact = [v.contact and k == "frag" for v, k in zip(items, of_kind, strict=True)]
        self._item_contact = jnp.asarray([*contact, False], jnp.bool_)
        # What each row does to a player that it touches, and what it keeps of its speed (`thrown.Touch`). The curves
        # are as long as the longest: the last point goes on, and one without points takes nothing.
        touches = [*self.touches, Touch(0.0, ()), *(v.touch for v in items)]
        most = max(2, *(len(t.impact) for t in touches))
        curves = [[*t.impact, *[t.impact[-1] if t.impact else (0.0, 0.0)] * (most - len(t.impact))] for t in touches]
        self._touch_curve = jnp.asarray(curves, f)
        self._elasticity = jnp.asarray([t.elasticity for t in touches], f)
        self._holds = jnp.asarray([*self.holds, math.inf, *(v.holds for v in items)], f)
        # How far over the point of an explosion its line and its distances start. A thrown grenade lies on the floor,
        # so its origin is higher than the point where it lies.
        lying = [0.0 if kind == "launcher" else REST_HEIGHT for kind in self.kinds]
        # The row of the two after the kinds is the blast of a cache.
        self._cache_kind = jnp.asarray(len(lying), jnp.int32)
        rises = (*lying, 0.0, *(0.0 if k == "launcher" else REST_HEIGHT for k in of_kind))
        self._rise = jnp.asarray([[0.0, 0.0, BLAST_RISE + r] for r in rises], f)
        # A wall stops the blast for an eye farther away than this (0 for the fire kinds: every wall stops them).
        self._penetration = jnp.asarray([*self.penetration, 0.0, *(v.penetration for v in items)], f)
        self._line_reach = self.line_reach()
        self._centers = jnp.asarray(batch.padded(g.centers, 0, (0,)), f)
        if self.features.c4:
            self._area_boxes = jnp.asarray(batch.padded(area_boxes(g.rects, g.heights), 0, (0,)), f)
            self._kill_distance = jnp.asarray(self.kill_distance(), f)
        # With a hull field its walls stop a blast (`_shares`), and the area matrices of a whole map are not built.
        self._blast = None
        if batch._hull_grid is None:
            # The last row is the blast of a cache, which has no radius of its own in the tables: the next wider one.
            wider = min(r for r in self.tables.radii if r >= CACHE_BLAST_RADIUS)
            cache = np.unpackbits(self.tables.blast[self.tables.radii.index(wider)], axis=1, count=n).astype(bool)
            matrices, rows = [*self.blast_matrices(n), cache], list(range(len(self.kinds) + 1))
            # An item with the radius of its kind shares the kind's matrix. A fire uses the wider of its two.
            for v, k, act in zip(items, of_kind, self._item_acts, strict=True):
                kind = self.kinds.index(k) if k in self.kinds else FRAG
                radius = max(v.radius, v.area[3]) if act in FIRE_KINDS else v.radius
                own = matrices[kind]
                unused = k == "launcher" and not self.features.launcher
                if radius <= 0.0 or radius == self.radius[kind] or k not in self.kinds or unused:
                    rows.append(kind)
                    continue
                if radius not in self.tables.radii:
                    raise SimCoreError(f"the blast tables hold no radius {radius} of a {k}; build the tables again")
                del own
                rows.append(len(matrices))
                packed = self.tables.blast[self.tables.radii.index(radius)]
                matrices.append(np.unpackbits(packed, axis=1, count=n).astype(bool))
            self._blast_row = jnp.asarray(rows, jnp.int32)
            self._blast = jnp.asarray(batch.padded(np.stack(matrices), False, (1, 2)))
        self._throw_arrays(batch, n)
        packed = batch.sim_map.ray_visibility
        assert packed is not None
        sight = np.unpackbits(packed, axis=1, count=n).astype(bool)
        self._sight = jnp.asarray(batch.padded(sight, False, (0, 1)))
        self._smoke_ticks = jnp.asarray(ticks(self.smoke_seconds), jnp.int32)
        self._range = jnp.asarray(self.launcher_range, f)
        # Only an attacker's launcher hit counts on the cache, which belongs to the defending side.
        self._attacks = jnp.asarray(batch.team == batch.sim_map.attacking_team)
        # Who can plant. A training region names no attacking side: there it is the team that attacks on stock maps.
        attackers = SECURITY_TEAM if batch.sim_map.attacking_team is None else batch.sim_map.attacking_team
        self._plants = jnp.asarray(batch.team == attackers)
        self._team = jnp.asarray(batch.team)
        self._friendly = jnp.asarray(self.friendly_factors, f)
        self._mates_set_off = jnp.asarray(self.set_off_by_mates, jnp.bool_)
        zone, self._spawn_side = spawn_zone_table(batch)
        self._spawn_zone = zone & self.spawn_areas
        # A player's release and the start of the fuse of each kind as the landing table has them (`_land_kind`).
        columns = [list(ENTITIES).index("molotov" if k == "fire" else k) if k != "launcher" else 0 for k in self.kinds]
        self._fuse_start = jnp.asarray([[ticks(FUSE_STARTS[c][0]), ticks(RELEASES[c][1])] for c in columns], jnp.int32)
        self._kind_release = jnp.asarray([[ticks(s) for s in RELEASES[c]] for c in columns], jnp.int32)
        # The bot team pulls a pin faster, and a stock bot holds its button for a while (`item_times`).
        bots = bot_team(batch.team, batch.sim_map.attacking_team)
        stock = np.zeros(bots.shape, np.bool_)
        stock[: len(self.uncooked)] = self.uncooked
        self._bot = jnp.asarray(bots)
        self._stock = jnp.asarray(stock)
        times = item_times(self.kinds)
        self._item_release, self._item_delay, self._item_fuse, self._charge_times = (jnp.asarray(t) for t in times)
        self._from_pin = jnp.asarray(self.fuse_from_pin)
        self._cookable = jnp.asarray(self.cookable)
        if self.features.fuse_timing:
            table.update(self._timing_columns(table["command_tick"].shape))
        if self.features.smoke:
            clouds = max(width, SMOKE_PLACES) if self.policy_throws else width
            # The smoke clouds have the first places, the dust of explosions the others.
            self._dust_first, places = clouds, clouds + max(clouds, int(self.features.c4))
            batch.state["smoke_center"] = np.zeros((rounds, places, 3), dtype=np.float32)
            batch.state["smoke_until"] = np.full((rounds, places), -1, dtype=np.int32)
            batch.state["dust"] = np.zeros((rounds, places), dtype=np.int32)
            by_kind = dict(zip(self.kinds, self.dust, strict=True))
            rounds_dust = [
                dust_of(act, load_table()[n]["entity"])
                for n, act in zip(KIT_LAUNCHERS, self._item_acts[self._first_round :], strict=True)
            ]
            of_items = [by_kind.get(k, 0) for k in of_kind[: self._first_round]]
            dust_rows = (*self.dust, 0, *of_items, *rounds_dust)
            self._dust = jnp.asarray(dust_rows, jnp.int32)
            self._dust_ticks = jnp.asarray([ticks(DUST_ROWS[row].seconds) for row in dust_rows], jnp.int32)
            batch.smoke_radius = self.smoke_radius
            batch.smoke_life_ticks = ticks(self.smoke_seconds)
        if self.features.fire:
            # Each value as a table by row (`_profile`); only the fire kinds and their items hold a fire.
            by_row = {FIRE: self.fire_values["fire"], INCENDIARY: self.fire_values["incendiary"]}
            for n, (v, k) in enumerate(zip(items, self._item_acts, strict=True)):
                if k in FIRE_KINDS and min(v.area) > 0.0:
                    if self._fire_given is not None and n < self._first_round:
                        by_row[len(self.kinds) + 1 + n] = self._fire_given[k]
                        continue
                    lifetime, every, start, radius, spread, damage = v.area
                    by_row[len(self.kinds) + 1 + n] = FireValues(
                        radius, start, spread, lifetime, every, damage, burst_damage=v.damage, burst_radius=v.radius
                    )
            self._flame_places = max(flame_places(v.tick_seconds) for v in by_row.values())
            count_of_rows = len(self.kinds) + 1 + len(items)

            def column(read: Any, dtype: Any) -> Any:
                return jnp.asarray([read(by_row[r]) if r in by_row else 0 for r in range(count_of_rows)], dtype)

            self._fire_ticks = column(lambda v: ticks(v.lifetime), jnp.int32)
            self._fire_spread = column(lambda v: v.spread_seconds, f)
            self._fire_start_radius = column(lambda v: v.start_radius, f)
            self._fire_radius = column(lambda v: v.radius, f)
            self._fire_damage = column(lambda v: v.damage, f)
            # The seconds between ticks in whole milliseconds, so the count of ticks in a simulation tick is exact.
            self._fire_every = column(lambda v: max(round(v.tick_seconds * 1000), 1), jnp.int32)
            # The batch's sight reads these: flames block a line, and a burning or backlit player is seen.
            batch.fire_sight = (self._fire_ticks, self._fire_spread, self._fire_start_radius, self._fire_radius)
            # Per command slot (the policy's slots included), a ring of `FIRE_RING` fires: where each burns, the area
            # and kind it started as and its first tick (-1: none), and which ring place the next one takes.
            slots = table["command_tick"].shape[1]
            batch.state["fire_center"] = np.zeros((rounds, slots, FIRE_RING, 3), dtype=np.float32)
            batch.state["fire_area"] = np.zeros((rounds, slots, FIRE_RING), dtype=np.int32)
            batch.state["fire_kind"] = np.full((rounds, slots, FIRE_RING), FIRE, dtype=np.int32)
            # The row of each fire's values (`_profile`); -1 for the values of its kind (`firesight.value_rows`).
            batch.state["fire_row"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
            batch.state["fire_start"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
            batch.state["fire_next"] = np.zeros((rounds, slots), dtype=np.int32)
            # When a sprinkler puts each fire out (-1: none does), and what each sprinkler does.
            batch.state["fire_out"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
            low, high = np.nanmin(g.rects[:, :2], axis=0), np.nanmax(g.rects[:, 2:4], axis=0)
            places = sprinklers.of_map(batch.sim_map.map_name, low, high)
            batch.state.update(sprinklers.start_state(rounds, places))
            self._sprinklers = jnp.asarray(places, f)
            out = [sprinklers.COOKED_OUT_SECONDS if c else sprinklers.OUT_SECONDS for c in self.cookable]
            self._out_ticks = jnp.asarray([ticks(s) for s in out], jnp.int32)
            # Per agent, the tick each of its flames goes out (the burn of `mapgen.sim.fire`); a past tick is free.
            batch.state["flame_until"] = np.full((rounds, agents, self._flame_places), -1, dtype=np.int32)
            # Which agents are prone. No simulator stance sets it yet (the gaits and the level-1 stance head have no
            # prone), so a host that models the stance writes it here; the burn reads it every tick.
            batch.state["prone"] = np.zeros((rounds, agents), dtype=bool)
        self._water = jnp.asarray(water.batch_table(batch.sim_map.water), f)
        if self.features.flash:
            batch.state["view_yaw"] = np.zeros((rounds, agents), dtype=np.float32)
            # No position yet: the first tick keeps the yaw.
            batch.state["view_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
            batch.state["blind_peak"] = np.zeros((rounds, agents), dtype=np.float32)
            batch.state["blind_from"] = np.zeros((rounds, agents), dtype=np.float32)
            batch.state["blind_ticks"] = np.zeros((rounds, agents), dtype=np.int32)
            # Until when a flash stops each agent that is a stock bot (`mapgen.sim.jaxstock`).
            batch.state["flashed_until"] = np.zeros((rounds, agents), dtype=np.int32)
        # From when to when each agent is deafened, and how much it still hears (`mapgen.sim.deafness`).
        batch.state["deaf_start"] = np.zeros((rounds, agents), dtype=np.int32)
        batch.state["deaf_end"] = np.zeros((rounds, agents), dtype=np.int32)
        batch.state["deaf_share"] = np.ones((rounds, agents), dtype=np.float32)
        # Where the last blast that struck each agent went off, and its tick (-1 for none): the hit direction.
        batch.state["blast_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        batch.state["blast_hit_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
        # The tick of the last blast or flash (not a burn or a bullet) that suppressed each agent, and by how much: the
        # engagement model's suppression reads it.
        batch.state["blast_strike_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
        # When each agent's hands are free again after its last throw, in seconds: its gun is drawn from then on
        # (`mapgen.sim.jaxguns.gun_tick`).
        batch.state["hands_free_at"] = np.full((rounds, agents), NEVER_THREW, dtype=np.float32)
        batch.state["blast_rise"] = np.zeros((rounds, agents), dtype=np.float32)
        if self.features.launcher or self.policy_throws:
            # Padded areas get no rectangle (NaN), so nothing is ever over one; the grid holds only real areas.
            grid = area_grid(g.rects)
            cells = batch.padded(grid[2], -1, (0, 1))
            self._floor = (
                jnp.asarray(batch.padded(g.rects, np.nan, (0,)), f),
                jnp.asarray(batch.padded(g.heights, 0, (0,)), f),
                (jnp.asarray(grid[0], f), jnp.asarray(grid[1]), jnp.asarray(cells)),
            )
        # The caches of the stages, which only the attackers' explosives and fires damage.
        objectives = [stage.objective for stage in batch.sim_map.stages]
        caches = [o if o is not None and o.kind == "cache" else None for o in objectives]
        # Smoke and flash do nothing to a cache: with only these on, a stage has no explosive that destroys one.
        on = self.features
        self.has_cache = any(caches) and (on.frag or on.launcher or on.fire or on.c4)
        if self.has_cache:
            self._is_cache = jnp.asarray([o is not None for o in caches])
            self._cache_at = jnp.asarray([(0.0, 0.0, 0.0) if o is None else o.position for o in caches], f)
            self._cache_area = jnp.asarray([0 if o is None else g.index[o.nav_areas[0]] for o in caches], jnp.int32)
            batch.state["cache_lost"] = np.zeros((rounds, len(caches)), dtype=np.float32)
            # The health of the cache of the active stage (infinite: it cannot fall now), from the hook of its health.
            batch.state["cache_left"] = np.full((rounds, len(caches)), np.inf, dtype=np.float32)
            # The stage of the cache that was destroyed in the last tick (-1: none), from the same hook.
            batch.state["cache_blast"] = np.full(rounds, -1, dtype=np.int32)
            # Whose explosive took health from the cache of each stage last, and the command slot of it.
            table["cache_by"] = np.zeros((rounds, len(caches)), dtype=np.int32)
            table["cache_slot"] = np.zeros((rounds, len(caches)), dtype=np.int32)
        if self.features.launcher:
            rects, heights, floor_grid = self._floor
            self._flight = (rects, heights, self._sight, jnp.asarray(flight_times(), f), floor_grid)
            self._aim_spread = jnp.asarray(self.aim_spread, f)
            self._kit_flights = jnp.asarray([self.flight_values(r) for r in kit_rounds()], f)
        if "kit_explosives" in batch.state:
            table["count"] = np.array(batch.state["kit_explosives"][..., : len(self.kinds)], dtype=np.int32)
        # What each agent holds, for the observation: a resupply sets it back to the starting counts.
        self._start = jnp.asarray(table["count"][0], jnp.int32)
        batch.state["explosive_count"] = np.array(table["count"], dtype=np.int32)
        return table

    @staticmethod
    def _timing_columns(shape: tuple[int, ...]) -> State:
        """`local`: the grenade goes off at its holder (in the hand, or dropped); `release`: the tick it leaves the
        hand; `drop_tick`: the tick a holder's death dropped it (-1: never), `drop_at` and `drop_area`: where."""
        return {
            "local": np.zeros(shape, dtype=bool),
            "release": np.full(shape, -1, dtype=np.int32),
            "drop_tick": np.full(shape, -1, dtype=np.int32),
            "drop_at": np.zeros((*shape, 3), dtype=np.float32),
            "drop_area": np.zeros(shape, dtype=np.int32),
        }

    def _with_victims(self, table: State, agents: int) -> State:
        """The command table with the blast-victim record added when `record_victims` is on."""
        if not self.record_victims:
            return table
        shape = (*table["command_tick"].shape, agents)
        extra = {"command_damage": np.zeros(shape, dtype=np.float32)} if self.record_damage else {}
        return {**table, "command_victims": np.zeros(shape, dtype=bool), **extra}

    @staticmethod
    def _with_policy_slots(table: State, agents: int, *, charges: bool = False) -> State:
        """The command table with one waiting slot per agent added after the scripted commands. With `charges` one
        more stands before them, for the charge that goes off in a tick."""
        rounds = table["command_tick"].shape[0]
        owners = np.append(np.zeros(int(charges), np.int32), np.arange(agents, dtype=np.int32))
        agents += int(charges)
        extra = {
            "command_tick": np.full((rounds, agents), -1, dtype=np.int32),
            "command_agent": np.tile(owners, (rounds, 1)),
            "command_kind": np.zeros((rounds, agents), dtype=np.int32),
            "command_target": np.zeros((rounds, agents), dtype=np.int32),
            "command_state": np.full((rounds, agents), WAITING, dtype=np.int32),
            "blast_tick": np.full((rounds, agents), -1, dtype=np.int32),
            "command_cook": np.zeros((rounds, agents), dtype=np.int32),
            "command_under": np.zeros((rounds, agents), dtype=np.int32),
            "command_cancel": np.zeros((rounds, agents), dtype=np.int32),
            "launch_point": np.zeros((rounds, agents, 3), dtype=np.float32),
            "launch_origin": np.zeros((rounds, agents, 3), dtype=np.float32),
            "launch_armed": np.zeros((rounds, agents), dtype=bool),
            "launch_speed": np.zeros((rounds, agents), dtype=np.float32),
            "launch_body": np.full((rounds, agents), -1, dtype=np.int32),
        }
        return {k: np.concatenate([table[k], extra[k]], axis=1) if k in extra else table[k] for k in table}

    def _touches(self, flies: Any, own: State, throws: tuple[Any, ...], core: State, tick: Any) -> tuple[Any, Any, Any]:
        """The players that the grenades of the slots `flies` touch in this tick: slots x agents, bool. Then the speed
        of each grenade there and the place. `throws` holds where each arc starts and ends, its first tick and its
        seconds in the air."""
        start, end, release, air = throws
        heights = self._heights(core)
        since = (tick - release).astype(jnp.float32) * TICK
        others = core["alive"] & (own["command_agent"][:, None] != jnp.arange(heights.shape[0]))
        who, speed, places = jax.vmap(
            lambda s, e, a, g, t, there: directhit.contact(
                s, e, a, g, t, jnp.minimum(t + TICK, a), core["positions"], heights, there
            )
        )(start, end, air, self._land_gravity[self._land_kind[own["command_kind"]]], since, others)
        return who & (flies & (since < air))[:, None], speed, places

    def _off_bodies(self, batch: JaxBatch, core: State, stops: Any, flights: tuple[Any, ...], key: Any) -> Any:
        """The end points, their areas and the seconds in the air (`directhit.fly_on`) of the command slots whose
        grenade a body `stops`. `flights` holds for every slot where that is, its area, the speed that the grenade
        keeps, the seconds until it goes off and its kind. One grenade a pass: most ticks have none."""
        places, areas, speeds, left, kinds = flights
        table = batch.breaking
        passed = None if table is None else breakage.opened(table, 0, core["breaking_taken"])

        def fly(loop: tuple[Any, ...]) -> tuple[Any, ...]:
            todo, points, where, air = loop
            i = jnp.argmax(todo)
            point, there, seconds = directhit.fly_on(
                places[i],
                speeds[i] * directhit.any_way(jax.random.fold_in(key, i)),
                self._land_gravity[self._land_kind[kinds[i]]],
                left[i],
                self._land_shape[self._land_kind[kinds[i]]],
                areas[i],
                self._floor,
                self._sight,
                batch._solid_grid,
                passed,
            )
            there = there.astype(where.dtype)
            return todo.at[i].set(False), points.at[i].set(point), where.at[i].set(there), air.at[i].set(seconds)

        return jax.lax.while_loop(lambda loop: loop[0].any(), fly, (stops, places, areas, left))[1:]

    @staticmethod
    def _heights(core: State) -> Any:
        """How high the hull of each player is in its stance."""
        still = jnp.zeros(core["alive"].shape, jnp.int32)
        stance = jnp.where(core["crouched"], 1, still) if "crouched" in core else still
        stance = jnp.where(core["prone"], 2, stance) if "prone" in core else stance
        return jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]

    def _meets(self, core: State, shooter: Any, eye: Any, values: Any, flown: tuple[Any, ...]) -> tuple[Any, ...]:
        """The flight `flown` (`launch`) of a round of `shooter` from `eye`, which the first player on its way stops:
        short of the round's arming distance as a dud that lies there, else it goes off on the body. Last comes the
        player that a dud met (-1: none). `values` are those of `launcher_flight.fly`. The way is the arc of the
        round's gravity to where it stops, without its wobble."""
        stop, point, where, armed, speed = flown
        start, gravity, arms, drag, appears = values[0], values[3], values[4], values[5], values[6]
        far = jnp.maximum(jnp.linalg.norm(point - eye), 1.0)
        unarmed = jnp.maximum(arms - appears, 0.0)
        reach = start * unarmed - 0.5 * drag * unarmed**2
        air = jnp.maximum(stop * TICK - appears, TICK)
        others = core["alive"] & (jnp.arange(core["alive"].shape[0]) != shooter)
        who, _, place = directhit.contact(
            eye, point, air, gravity, 0.0, air, core["positions"], self._heights(core), others
        )
        met, body = who.any(), jnp.argmax(who)
        way = jnp.linalg.norm(place - eye)
        dud = met & (way < reach)
        after = way / start
        # An armed round keeps the pace of its flight up to the body, a rocket's climb in speed included.
        there = jnp.where(dud, after, way / far * air)
        there = jnp.maximum(jnp.ceil((appears + there) / TICK), 1.0)
        return (
            jnp.where(met, jnp.minimum(there, stop), stop).astype(stop.dtype),
            jnp.where(met, place, point),
            jnp.where(met, core["area_index"][body], where).astype(where.dtype),
            jnp.where(met, ~dud, armed),
            jnp.where(dud, start - drag * after, speed),
            jnp.where(dud, body, -1).astype(jnp.int32),
        )

    def _busy(self, own: State, hand: Any, burning: Any, live: Any, dead: Any, tick: Any) -> Any:  # noqa: PLR0917
        """The command slots with something to do in this tick: a command that is due, a grenade that goes off, a fire
        that hits (`burning`, None: no fires), and an armed grenade or a charge whose holder is `dead` (per agent).
        `hand` holds which grenades stay in the hand, their release and their drop (None: no timing)."""
        state, kind, blast = own["command_state"], own["command_kind"], own["blast_tick"]
        armed = state == PENDING
        works = live & (((own["command_tick"] == tick) & (state < 0)) | (armed & (blast == tick)))
        if burning is not None:
            works = works | burning
        orphan = armed & dead[own["command_agent"]]
        if self.features.c4:
            # After the end of a round too.
            works = works | (orphan & (kind == C4))
        if hand is not None:
            local, release, drop_tick = hand
            falls = jnp.where(local, (drop_tick < 0) & (blast > tick), tick < release)
            works = works | (live & orphan & (kind != LAUNCHER) & falls)
        return works

    def _damage_factor(self, thrower: Any, in_spawn: Any) -> Any:
        """Per agent, the factor on the damage `thrower`'s explosive does to it, as the game scales every kind of
        damage: 1 for an enemy and for the thrower itself; for a teammate the friendly factor, or the spawn-area
        factor when the teammate or the thrower is in a spawn area (`in_spawn`, per agent)."""
        return friendly_factor(self._team, in_spawn, self._friendly, thrower)

    def _burn(  # noqa: PLR0917
        self,
        fire: dict[str, Any],
        i: int,
        starts: Any,
        centre: Any,
        kind: Any,
        row: Any,
        source: Any,
        due: Any,
        tick: Any,
        eyes: Any,
        shares: Any,
        alive: Any,
        factor: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """Burn the agents in the fires of command slot `i` this tick, then start its new fire when `starts` (`fire`
        is updated in place). `due` is how often each fire of the ring hits this tick (`_fire_due`) and `shares`
        (ring x A) what reaches each agent (`_shares`). `factor` scales the damage per agent (`_damage_factor`); a
        hit that takes no health is no hit, so it sets nobody alight. Returns who is hurt, by how much (the fires of
        one slot add up), the centre of the nearest fire that reached each agent, and how many fires hit it."""
        rows = value_rows(jnp, fire["fire_row"][i], fire["fire_kind"][i])
        radius = self._fire_radius_now(rows, tick - fire["fire_start"][i])
        centres = fire["fire_center"][i]
        away = jnp.linalg.norm(eyes[:, None] - centres[None] - self._rise[fire["fire_kind"][i]][None], axis=-1)
        falloff = jnp.maximum(1.0 - away / jnp.maximum(radius[None], 1.0), 0.0)  # A x ring
        strength = self._fire_damage[rows] * due
        damage = jnp.where(alive[:, None], strength[None] * falloff * shares.T * factor[:, None], 0.0)
        place = fire["fire_next"][i] % FIRE_RING
        for name, value in (
            ("fire_center", centre),
            ("fire_area", source),
            ("fire_kind", kind),
            ("fire_row", row),
            ("fire_start", tick),
            ("fire_out", -1),
        ):
            fire[name] = fire[name].at[i, place].set(jnp.where(starts, value, fire[name][i, place]))
        fire["fire_next"] = fire["fire_next"].at[i].add(starts.astype(jnp.int32))
        hits = damage > 0.0
        # The nearest fire (by distance) among the ones that reached the agent gives the hit direction.
        away = jnp.where(hits, away, jnp.inf)
        return (
            hits.any(axis=-1),
            damage.sum(axis=-1),
            centres[jnp.argmin(away, axis=-1)],
            hits.sum(axis=-1),
        )

    def _sprinkle(  # noqa: PLR0917 - one tick of the sprinklers
        self, core: State, fire: dict[str, Any], burnt: Any, struck: Any, live: Any, tick: Any
    ) -> State:
        """The sprinklers after what hit them in this tick (`mapgen.sim.sprinklers`); `fire` loses the fires that they
        put out."""
        start, hits = sprinklers.hit(core["sprinkler_from"], core["sprinkler_hits"], burnt & live, struck & live, tick)
        burns = fire["fire_start"] >= 0
        found = sprinklers.looks_at(self._sprinklers, start, fire["fire_center"], tick) & burns & (fire["fire_out"] < 0)
        out = jnp.where(found, tick + self._out_ticks[fire["fire_kind"]], fire["fire_out"])
        gone = burns & (out >= 0) & (out <= tick)
        fire["fire_start"], fire["fire_out"] = jnp.where(gone, -1, fire["fire_start"]), jnp.where(gone, -1, out)
        return {**core, "sprinkler_from": start, "sprinkler_hits": hits}

    def _fire_due(self, start: Any, kinds: Any, tick: Any) -> Any:
        """How often each fire (first tick `start`, -1 for none) hits in this tick: every `_fire_every` milliseconds of
        its life, the first time one period after the start."""
        since = tick - start
        every = self._fire_every[kinds]
        due = since * TICK_MS // every - (since - 1) * TICK_MS // every
        burning = (start >= 0) & (since > 0) & (since <= self._fire_ticks[kinds])
        return jnp.where(burning, due, 0).astype(jnp.float32)

    def _fire_radius_now(self, kinds: Any, since: Any) -> Any:
        """The radius of fires of `kinds`, `since` ticks after they started."""
        grown = jnp.minimum(since.astype(jnp.float32) * TICK / jnp.maximum(self._fire_spread[kinds], 1e-6), 1.0)
        start = self._fire_start_radius[kinds]
        return start + (self._fire_radius[kinds] - start) * grown

    def _burn_players(  # noqa: PLR0917
        self,
        until: Any,
        prone: Any,
        ignited: Any,
        health: Any,
        alive: Any,
        positions: Any,
        live: Any,
        tick: Any,
        hurtable: Any,
    ) -> tuple[Any, Any, Any]:
        """One tick of the players' burn: the flames already lit deal damage, those of a player who is
        prone, dead or in water go out, a
        burning player sets the others near it alight once a second (not one that others cannot hurt: `hurtable`), and
        the fire's hits (`ignited`) add a flame.
        Returns the health, the alive flags and the flames' end ticks."""
        flames = (until > tick).sum(axis=-1)
        every = max(round(FLAME_TICK_SECONDS * 1000), 1)
        due = ((tick + 1) * TICK_MS // every - tick * TICK_MS // every).astype(jnp.float32)
        hurt = live & alive & (flames > 0)
        health = jnp.where(hurt, jnp.maximum(health - FLAME_DAMAGE * flames * due, 0.0), health)
        alive = alive & ~(hurt & (health <= 0.0))
        # Water puts a player out as going prone does, and keeps new flames off.
        prone = prone | (water.depth(jnp, self._water, positions) >= water.OUT_DEPTH)
        until = jnp.where((prone | ~alive)[:, None], -1, until)
        burning = alive & ((until > tick).sum(axis=-1) > 0)
        spread_every = round(SPREAD_SECONDS * 1000)
        spread = (tick + 1) * TICK_MS // spread_every - tick * TICK_MS // spread_every > 0
        gap = jnp.linalg.norm(positions[:, None, :] - positions[None], axis=-1)  # target x source
        near = burning[None] & (gap <= SPREAD_RADIUS) & ~jnp.eye(gap.shape[0], dtype=bool)
        lit = jnp.where(spread & live & alive & ~prone & hurtable, near.sum(axis=-1), 0)
        lit = lit + jnp.where(live & alive & ~prone, ignited, 0)
        # The new flames take the places that end first (free places first).
        rank = jnp.argsort(jnp.argsort(until, axis=-1), axis=-1)
        taken = rank < jnp.minimum(lit, until.shape[-1])[:, None]
        until = jnp.where(taken, tick + ticks(FLAME_SECONDS), until)
        return health, alive, until

    @staticmethod
    def _may_attack(core: State) -> Any:
        """Who can begin an attack: a throw, a plant or a launcher shot. Nobody with the eyes under water or too long in
        the enemy's spawn area (`mapgen.sim.jaxrestricted`). The trigger of a charge that lies already works there
        (`_trigger`)."""
        return (core["under_water"] == 0.0) & ~core.get("weapon_locked", jnp.asarray(False))

    def _take_requests(self, core: State, own: State, tick: Any) -> State:
        """Fill the agents' free slots with this tick's throw requests."""
        agents = own["count"].shape[0]
        wanted = idle_intents(agents)._replace(
            throw_kind=core["throw_request_kind"], throw_area=core["throw_request_area"]
        )
        allowed = allowed_throws(wanted, own["count"])
        area = allowed.throw_area
        target = self._area_index[jnp.clip(area, 0, self._area_index.shape[0] - 1)]
        known = (area >= 0) & (area < self._area_index.shape[0]) & (target >= 0)
        slot = slice(self._static_slots, None)
        free = own["command_state"][slot] != PENDING
        if self.features.c4:
            ready = _can_lay(own, tick)
            # Nobody throws with the plant button down, and who asks for both plants the charge where they can.
            ready = ready & ~(core["plant_request"] & core["can_plant"])
            free = free & ((allowed.throw_kind != C4) | ready) & (own["plant_start"] < 0)
        take = known & (allowed.throw_kind >= 0) & free & self._may_attack(core) & ~core["round_over"]
        out = dict(own)
        out["command_tick"] = own["command_tick"].at[slot].set(jnp.where(take, tick, own["command_tick"][slot]))
        out["command_kind"] = (
            own["command_kind"].at[slot].set(jnp.where(take, allowed.throw_kind, own["command_kind"][slot]))
        )
        out["command_target"] = own["command_target"].at[slot].set(jnp.where(take, target, own["command_target"][slot]))
        out["command_state"] = own["command_state"].at[slot].set(jnp.where(take, WAITING, own["command_state"][slot]))
        if "throw_request_at" in core:
            at = jnp.where(take[:, None], core["throw_request_at"], own["command_at"][slot])
            out["command_at"] = own["command_at"].at[slot].set(at)
        return out

    def tick(  # noqa: PLR0912, PLR0915
        self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any
    ) -> tuple[State, State]:
        if self.policy_throws:
            own = self._take_requests(core, own, tick)
        count, state, blast_tick = own["count"], own["command_state"], own["blast_tick"]
        gain = core.get("grenade_gain")
        if gain is not None:
            # The grenades the engagement hook's drops took (a death) and gave (a pickup) since this hook last ran.
            count = count + gain
        # The counts a spawn gives: those of the kit of this life (`mapgen.sim.jaxkits`), or the same ones always.
        start = core["kit_explosives"][:, : len(self.kinds)] if "kit_explosives" in core else self._start
        resupplied = core.get("resupplied")
        if resupplied is not None:
            count = jnp.where(resupplied[:, None] & ~core["round_over"], start, count)
        respawned = core.get("respawned")
        # Whose life ended since the last tick, and where: a player who is back at once stood there a tick ago.
        lost, fell_at, fell_in = ~core["alive"], core["positions"], core["area_index"]
        if respawned is not None:
            lost = lost | respawned
            if "stood_at" in own:
                back = respawned & jnp.isfinite(own["stood_at"]).all(axis=-1)
                fell_at = jnp.where(back[:, None], own["stood_at"], fell_at)
                fell_in = jnp.where(back, own["stood_in"], fell_in)
            # A new life has the explosives of its kit again, whatever the old one threw or dropped.
            count = jnp.where(respawned[:, None], start, count)
            # And it did not walk from where the old one stood.
            own = {
                **own,
                **{
                    k: jnp.where(respawned[:, None], jnp.nan, own[k]) for k in ("stood_at", "last_position") if k in own
                },
            }
        alive, health, area, positions = core["alive"], core["health"], core["area_index"], core["positions"]
        charges = self.features.c4
        charge: State = {}
        if charges:
            own, pulls = self._trigger(batch, core, own, lost, tick)
            state, blast_tick = own["command_state"], own["blast_tick"]
            charge = {k: own[k] for k in CHARGE_KEYS}
            own, core, charge, count, busy = self._plant_and_take_back(batch, core, own, charge, count=count, tick=tick)
            state, blast_tick = own["command_state"], own["blast_tick"]
        live = ~core["round_over"]
        in_spawn = in_own_spawn_zone(self._spawn_zone, self._spawn_side, core)
        hurtable = unshielded(core)
        cache_lost = core.get("cache_lost")
        if cache_lost is not None:
            cache_lost = jnp.zeros_like(cache_lost)
        smoke_center, smoke_until = core.get("smoke_center"), core.get("smoke_until")
        dust = core.get("dust")
        fire = {
            k: core.get(k)
            for k in ("fire_center", "fire_area", "fire_kind", "fire_row", "fire_start", "fire_next", "fire_out")
        }
        kills = own["blast_kills"]
        bill = supply.owed(core)
        ignited = jnp.zeros(alive.shape, jnp.int32)
        victims = own.get("command_victims")
        damage = own.get("command_damage")
        blast_from, blast_hit_tick = core["blast_from"], core["blast_hit_tick"]
        hands_free_at = jnp.where(alive, core["hands_free_at"], NEVER_THREW)
        if charges:
            charged = self._profile(C4, own["charge_item"]) if "charge_item" in own else C4
            # The trigger is pressed and then put away.
            away = charge["charge_tick"] - self._fuse[charged] + self._charge_times[charged, 1]
            hands_free_at = jnp.where(pulls, (away.astype(jnp.float32) * TICK)[: alive.shape[0]], hands_free_at)
            hands_free_at = jnp.where(jnp.isfinite(busy), busy, hands_free_at)
        blast_rise = jnp.zeros(alive.shape, jnp.float32)
        eyes = batch._eyes(core)
        punch = jnp.full(alive.shape, jnp.nan, jnp.float32)
        deaf = deafness.Deafness(*(core[k] for k in deafness.KEYS))
        flash = self.features.flash
        if flash:
            if self.view_turns and "view_memory_tick" in core:
                point, remembered = remembered_view_point(
                    jnp,
                    tick,
                    VIEW_MEMORY,
                    seen_tick=core["view_memory_tick"],
                    seen_point=core["view_memory_point"],
                    heard_tick=core.get("view_heard_tick"),
                    heard_point=core.get("view_heard_point"),
                )
                limit = jnp.radians(turning.turn_limit("stand").yaw) * TICK
                yaw = turned_view(
                    jnp,
                    core["view_yaw"],
                    core["view_from"],
                    positions,
                    sight,
                    point=point,
                    remembered=remembered,
                    max_turn=limit,
                )
            else:
                yaw = stand_in_yaw(jnp, core["view_yaw"], core["view_from"], positions, sight)
            yaw = driven_yaw(jnp, core.get("view"), yaw)
            blind = (core["blind_peak"], core["blind_from"], core["blind_ticks"])
            stopped = core["flashed_until"]
        timing = self.features.fuse_timing
        local, release = own.get("local"), own.get("release")
        drop_tick, drop_at, drop_area = own.get("drop_tick"), own.get("drop_at"), own.get("drop_area")
        land_point = own.get("land_point")
        land_release, land_air, press_at = own.get("land_release"), own.get("land_air"), own.get("press_at")
        land_from, land_row, land_late = own.get("land_from"), own.get("land_row"), own.get("land_late")
        land_item = own.get("land_item")
        targets = own["command_target"]
        # Who throws prone: a host that models the stance writes ``prone`` in the core state. Without it nobody does.
        lying = core["prone"].astype(jnp.int32) if "prone" in core else jnp.zeros(alive.shape, jnp.int32)
        if self.policy_throws:
            # The horizontal velocity over the last tick: a step up a stair is a snap, not a speed. An agent that was
            # dead a tick ago has none, so a respawn is not a move.
            steps = positions[:, :2] - own["stood_at"][:, :2]
            velocity = jnp.where(alive[:, None] & jnp.isfinite(steps), steps / TICK, 0.0)
            # And the vertical one of a thrower in the air (a jump or a fall).
            rose = positions[:, 2] - own["stood_at"][:, 2]
            flown = core.get("airborne", jnp.zeros_like(alive)) & alive & jnp.isfinite(rose)
            rise = jnp.where(flown, rose / TICK, 0.0)
            assert land_release is not None
            assert land_air is not None
            leaves = (
                live & (own["command_state"] == PENDING) & (own["command_kind"] != LAUNCHER) & (land_release == tick)
            )
            if local is not None:
                leaves = leaves & ~local
            # The grenade leaves the hand where the thrower is now, not where they were at the press.
            thrower = own["command_agent"]
            there = leaves & ~lost[thrower]
            again, land_point, land_air, blast_tick, land_row = self._leave(
                batch, own, core, there, lying, blast_tick, tick, velocity
            )
            walked = jnp.where((there & ~again)[:, None], positions[thrower, :2] - own["press_at"], 0.0)
            # A throw of the press keeps the aim of the press. Its thrower's vertical speed then changes how long it is
            # in the air (on level ground by twice that speed over the gravity), and so how far it gets.
            kinds = own["command_kind"]
            rising = leaves & ~again
            extra = jnp.where(rising, 2.0 * rise[thrower] / self._land_gravity[self._land_kind[kinds]], 0.0)
            air = jnp.where(extra != 0.0, jnp.maximum(land_air + extra, TICK), land_air)
            longer = (air - land_air) / jnp.maximum(land_air, TICK)
            higher = (land_point[:, :2] - own["press_at"]) * longer[:, None]
            drift = jnp.where(again[:, None], 0.0, velocity[thrower] * air[:, None] + higher)
            # A round that goes off on contact does so later or earlier with it. A fuse runs on as it was.
            moved = jnp.round((air - land_air) / TICK).astype(blast_tick.dtype)
            later_blast = jnp.maximum(blast_tick + moved, tick + 1)
            blast_tick = jnp.where((moved != 0) & ~self._from_pin[kinds], later_blast, blast_tick)
            land_air = air.astype(land_air.dtype)
            carried = drift + walked
            chosen = None
            if "command_at" in own:
                # A grenade whose fuse ends in the air never comes to its point.
                chosen = leaves & (jnp.abs(land_point - own["command_at"][:, :3]).max(axis=-1) < 1.0)
            land_point, targets = self._carry(batch, leaves, land_point, targets, carried, chosen)
            assert land_from is not None
            assert land_late is not None
            land_late = jnp.where(leaves, 0, land_late)
            land_from = jnp.where(leaves[:, None], _hands(core, eyes)[own["command_agent"]], land_from)
            # A grenade that touches a player hurts an enemy and flies off (`mapgen.sim.directhit`), its fuse running
            # on. A molotov flies through.
            arc_from = land_release + land_late
            flies = live & (own["command_state"] == PENDING) & (land_release >= 0) & (tick >= arc_from)
            flies = flies & (own["command_kind"] != LAUNCHER) & (own["command_kind"] != FIRE) & (blast_tick > tick)
            if local is not None:
                flies = flies & ~local
            # A throw is cooked to go off as it lands, so it has no slide: its arc ends at `land_point`.
            arc = jnp.minimum(land_air, (blast_tick - arc_from).astype(jnp.float32) * TICK)
            arc_end = land_point
            if self._through is not None:
                # A throw at a whole pane is followed until the pane.
                row = jnp.maximum(land_row, 0)
                at_pane = (land_row >= 0) & (land_late == 0) & (self._through["after"][row, 0] <= land_air + TICK / 2)
                arc_end = jnp.where(at_pane[:, None], self._through["first"][row], land_point)
            touched, speed, places = self._touches(flies, own, (land_from, arc_end, arc_from, arc), core, tick)
            stops, body = touched.any(axis=-1), jnp.argmax(touched, axis=-1)
            thrown_kind = own["command_kind"]
            thrown_row = thrown_kind if land_item is None else self._profile(thrown_kind, land_item)
            foes = self._team[thrower][:, None] != self._team
            if land_item is not None:
                # A frag that goes off at its first contact goes off at a player too, friend or foe.
                bursts_there = stops & self._contact_of(land_item)
                blast_tick = jnp.where(bursts_there, tick, blast_tick)
                land_point = jnp.where(bursts_there[:, None], places, land_point)
                land_air = jnp.where(bursts_there, (tick - arc_from).astype(jnp.float32) * TICK, land_air)
                targets = jnp.where(bursts_there, area[body], targets).astype(targets.dtype)
                land_row = jnp.where(bursts_there, -1, land_row)
                flies_off = stops & ~bursts_there
            else:
                flies_off = stops
            kept = self._elasticity[thrown_row] * jnp.where(
                foes[jnp.arange(stops.shape[0]), body], directhit.ENEMY_KEEPS, 1.0
            )
            # Its next arc starts with the next tick. A charge has no timer: it flies until it lies.
            longest = directhit.POINTS * directhit.STEP
            left = jnp.maximum(blast_tick - tick - 1, 0).astype(jnp.float32) * TICK
            left = jnp.where(thrown_kind == C4, longest, left)
            ends, end_areas, end_air = self._off_bodies(
                batch,
                core,
                flies_off,
                (places, area[body], kept * speed, left, thrown_kind),
                jax.random.fold_in(key, TOUCH_STREAM),
            )
            land_point = jnp.where(flies_off[:, None], ends, land_point)
            land_from = jnp.where(flies_off[:, None], places, land_from)
            land_air = jnp.where(flies_off, end_air, land_air)
            land_late = jnp.where(flies_off, tick + 1 - land_release, land_late)
            land_row = jnp.where(flies_off, -1, land_row)
            targets = jnp.where(flies_off, end_areas, targets).astype(targets.dtype)
            lies_at = tick + 1 + jnp.ceil(end_air / TICK).astype(blast_tick.dtype)
            blast_tick = jnp.where(flies_off & (thrown_kind == C4), lies_at, blast_tick)
            # A teammate, and a protected player, lose no health to it.
            touched = touched & foes & hurtable
            taken = jax.vmap(directhit.taken)(self._touch_curve[thrown_row], speed)
            bruise = jnp.where(touched, jnp.minimum(taken[:, None], health), 0.0)
            hurt = touched.any(axis=0)
            health = jnp.where(hurt, jnp.maximum(health - bruise.sum(axis=0), 0.0), health)
            blast_from = jnp.where(hurt[:, None], land_from[jnp.argmax(touched, axis=0)], blast_from)
            blast_hit_tick = jnp.where(hurt, tick, blast_hit_tick)
            felled = touched & hurt & (health <= 0.0)
            kills = kills + felled.any(axis=0).sum().astype(jnp.int32)
            if bill:
                # One player touches a victim in a tick at most a few times; the first counts for all.
                by = own["command_agent"][jnp.argmax(touched, axis=0)]
                bill = supply.note(bill, by, bruise.sum(axis=0), felled.any(axis=0))
            alive = alive & ~felled.any(axis=0)
        launcher = self.features.launcher
        command_tick = own["command_tick"]
        if launcher:
            launch_point, launch_armed, launch_speed = own["launch_point"], own["launch_armed"], own["launch_speed"]
            launch_origin, launch_body = own["launch_origin"], own["launch_body"]
            stream = jax.random.fold_in(key, LAUNCH_STREAM)
            draws = jnp.concatenate([aim_noise(stream, (2,)), jax.random.normal(jax.random.fold_in(stream, 1), (2,))])
            last = own["last_position"]
            moving = jnp.isfinite(last).all(axis=-1) & (jnp.linalg.norm(positions - last, axis=-1) > 0)
            # One round flies per round per tick (`defer_launches`): the flight of the first due launcher command
            # is worked out once here, and the loop below takes it when that command fires.
            waiting = live & (state == WAITING)
            command_tick = defer_launches(command_tick, waiting, own["command_kind"], tick)
            first = jnp.argmax(waiting & (own["command_kind"] == LAUNCHER) & (command_tick == tick))
            shooter, aim_at = own["command_agent"][first], targets[first]
            if self.features.fire:
                enemy = alive & (self._team != self._team[shooter])
                apart = jnp.where(enemy, jnp.linalg.norm(positions - positions[shooter], axis=-1), jnp.inf)
                aim_at = jnp.where(aim_at < 0, area[jnp.argmin(apart)], aim_at)

            aim_point = self._centers[aim_at]
            if "command_at" in own:
                point = own["command_at"][first, :3]
                aim_point = jnp.where(jnp.isfinite(point).all(), point, aim_point)

            table = batch.breaking
            passed = None if table is None else breakage.opened(table, 0, core["breaking_taken"])

            values = jnp.asarray(self.flight_values(), jnp.float32)
            if "kit_launcher" in core:
                values = self._kit_flights[launcher_in_use(core, shooter, count[shooter, LAUNCHER])[0]]
            eye = positions[shooter] + jnp.asarray([0.0, 0.0, EYE_HEIGHT], positions.dtype)
            aimed = None
            if "launch_direction" in core:
                aimed = batch._eyes(core)[shooter], core["launch_direction"][shooter]
                eye = jnp.where(jnp.isfinite(aimed[1]).all(), aimed[0], eye)

            def shot() -> Any:
                flown = self.launch(
                    jnp,
                    positions[shooter],
                    moving[shooter],
                    aim_point,
                    self._aim_spread[shooter],
                    draws,
                    area[shooter],
                    self._flight,
                    jax.random.uniform(jax.random.fold_in(stream, 2), (self.wobbles(), 2), minval=-1.0, maxval=1.0),
                    batch._solid_grid,
                    passed,
                    aimed,
                    values,
                )
                return self._meets(core, shooter, eye, values, flown)

            # A loop of at most one pass: a tick in which nobody fires a launcher works out no flight.
            fires = (waiting & (own["command_kind"] == LAUNCHER) & (command_tick == tick)).any()
            none = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(shot))
            flight = jax.lax.while_loop(
                lambda loop: loop[0], lambda _: (jnp.zeros((), jnp.bool_), shot()), (fires, none)
            )[1]
        # What goes off this tick is known before the loop: nothing goes off in the tick of its own command.
        kinds, throwers = own["command_kind"], own["command_agent"]
        slots = state.shape[0]
        # A grenade that another player's blast set off hurts as that player's.
        owners = throwers
        if self.policy_throws:
            by = own["loose_by"]
            owners = throwers.at[self._static_slots :].set(jnp.where(by >= 0, by, throwers[self._static_slots :]))
        profiles = kinds if land_item is None else self._profile(kinds, land_item)
        acts = self._acts[profiles]  # the kind of the effect: a launcher round can burn or smoke
        spots = self._centers[targets]
        if self.policy_throws:
            assert land_point is not None
            spots = land_point
        if launcher:
            spots = jnp.where((kinds == LAUNCHER)[:, None], launch_point, spots)
        sources = targets
        if local is not None:
            on_floor = own["drop_tick"] >= 0
            here = jnp.where(on_floor[:, None], own["drop_at"], positions[throwers])
            spots = jnp.where(local[:, None], here, spots)
            sources = jnp.where(local, jnp.where(on_floor, own["drop_area"], area[throwers]), sources)
        going = live & (state == PENDING) & (blast_tick == tick)
        bursts = going & (blasting(jnp, acts, self._radius) | (kinds == FLASH))
        if charges:
            bursts = bursts.at[self.charge_slot].set(going[self.charge_slot])
        caches = slice(alive.shape[0], alive.shape[0] + (self._is_cache.shape[0] if self.has_cache else 0))
        rows = [(bursts, spots, kinds, sources)]
        if fire["fire_start"] is not None:
            flames_at, flames_kind, flames_area = (core[k] for k in ("fire_center", "fire_kind", "fire_area"))
            flames_row = value_rows(jnp, core["fire_row"], flames_kind)
            fire_due = jnp.where(live, self._fire_due(fire["fire_start"], flames_row, tick), 0.0)
            rows.append(
                (fire_due.reshape(-1) > 0, flames_at.reshape(-1, 3), flames_kind.reshape(-1), flames_area.reshape(-1))
            )
            # The fires and blasts of this tick that reach a sprinkler start it.
            scorched = sprinklers.reached(
                self._sprinklers,
                flames_at.reshape(-1, 3) + self._rise[flames_kind.reshape(-1)],
                self._fire_radius_now(flames_row.reshape(-1), (tick - fire["fire_start"]).reshape(-1)),
            )
            scorched = (scorched & (fire_due.reshape(-1) > 0)[:, None]).any(axis=0)
            fiery = (acts == FIRE) | (acts == INCENDIARY)
            bangs = bursts & (kinds != FLASH) & ~(fiery & (water.depth(jnp, self._water, spots) > 0.0))
            if launcher:
                bangs = bangs & ((kinds != LAUNCHER) | launch_armed)
            wet = sprinklers.reached(self._sprinklers, spots + self._rise[kinds], self._radius[profiles])
            scorched = scorched | (wet & (bangs & fiery)[:, None]).any(axis=0)
            shaken = (wet & (bangs & ~fiery)[:, None]).any(axis=0)
        if cache_lost is not None:
            rows.append(self._cache_row(core))
            if fire["fire_start"] is not None:
                goes_off, there = rows[-1][:2]
                near = sprinklers.reached(
                    self._sprinklers, there + self._rise[self._cache_kind], jnp.full(1, CACHE_BLAST_RADIUS)
                )
                shaken = shaken | (near & goes_off[:, None]).any(axis=0)
        columns = (jnp.concatenate(column) for column in zip(*rows, strict=True))
        loose, laid_loose, first_loose = {}, None, caches.stop
        if self.policy_throws:
            assert land_release is not None
            assert land_air is not None
            assert land_late is not None
            # The grenades that lie: a blast can set them off.
            loose, mine = {k: own[k] for k in ("loose_left", "loose_by")}, slice(self._static_slots, None)
            rested = {**own, "command_state": state, "blast_tick": blast_tick}
            rests = self._rests(rested, (land_release + land_late)[mine], land_air[mine], tick)
            rests = rests & jnp.isfinite(loose["loose_left"]) & (kinds[mine] != LAUNCHER) & (kinds[mine] != C4)
            loose_at = spots[mine] + self._rise[kinds[mine]]
            laid_loose = (rests, loose_at, sources[mine])
            factors = jax.random.uniform(
                jax.random.fold_in(key, SET_OFF_STREAM), rests.shape, minval=SET_OFF_DRAW[0], maxval=SET_OFF_DRAW[1]
            )
            loose_waits = tick + jnp.round(factors * SET_OFF_SECONDS / TICK).astype(jnp.int32)
        shares = self._shares(batch, *columns, core, charge, None if land_item is None else profiles, laid_loose)
        if cache_lost is not None:
            shares, cache_shares = shares[:-1], shares[-1]
        if fire["fire_start"] is not None:
            fire_shares = shares[slots:].reshape(slots, FIRE_RING, -1)[..., : alive.shape[0]]
            if cache_lost is not None:
                burns_for = jnp.repeat(self._attacks[owners], FIRE_RING)
                since = (tick - fire["fire_start"]).reshape(-1)
                burnt_off = self._cache_loss(
                    flames_at.reshape(-1, 3) + self._rise[flames_kind.reshape(-1)],
                    self._fire_radius_now(flames_row.reshape(-1), since),
                    self._fire_damage[flames_row.reshape(-1)] * fire_due.reshape(-1) * burns_for,
                    shares[slots:, caches],
                    CACHE_FIRE_HALF_WIDTH,
                )
                by_slot = burnt_off.reshape(slots, FIRE_RING, -1).sum(axis=1)
        if batch._breaking is not None:
            burning = (kinds == FLASH) | (acts == FIRE) | (acts == INCENDIARY)
            breaks = bursts & ~burning
            if launcher:
                breaks = breaks & ((kinds != LAUNCHER) | launch_armed)
            flying = live & (state == PENDING) & (kinds != LAUNCHER)
            if local is not None:
                flying = flying & ~local
            arcs = {"land_from": land_from, "land_point": land_point, "land_air": land_air, "land_row": land_row}
            arcs["land_late"] = land_late
            throws = {**own, **arcs}
            taken = self._breaks(batch, core, throws, breaks, spots, kinds, flying, tick, profiles)
            core = {**core, "breaking_taken": taken}
        if cache_lost is not None:
            hurting = bursts & (kinds != FLASH) & (acts != FIRE) & (acts != INCENDIARY) & self._attacks[owners]
            if launcher:
                hurting = hurting & ((kinds != LAUNCHER) | launch_armed)
            blown_off = self._cache_loss(
                spots + self._rise[kinds],
                self._radius[profiles],
                self._damage[profiles] * hurting,
                shares[:slots, caches],
            )
            by_slot = blown_off + (by_slot if fire["fire_start"] is not None else 0.0)
            cache_lost = by_slot.sum(axis=0)
            if bill:
                here = core["stage"].astype(jnp.int32)
                now = jnp.where(live & ~jnp.asarray(core.get("counterattack", False)), by_slot[:, here], 0.0)
                of_each = jnp.zeros(alive.shape, jnp.float32).at[owners].add(now)
                goes_off = live & (core["cache_blast"] >= 0)
                core = supply.cache_gone(core, goes_off, own["cache_by"][core["cache_blast"]], of_each)
            most = jnp.argmax(by_slot, axis=0)
            hit = cache_lost > 0.0
            cache_by, cache_slot = own["cache_by"][core["cache_blast"]], own["cache_slot"][core["cache_blast"]]
            if charges:
                # A charge that destroys the cache of the ordered area did its order, however far it lay. That is said
                # in the tick of the blast: the round can end with the cache, and then no further tick is played.
                sender, wanted = throwers[self.charge_slot], own["charge_order"]
                there = self._area_index[jnp.clip(wanted[sender], 0, self._area_index.shape[0] - 1)]
                falls = hit & (cache_lost >= core["cache_left"]) & (most == self.charge_slot)
                fell = (falls & (self._cache_area == there)).any() & (wanted[sender] >= 0)
                own = {**own, "charge_near": own["charge_near"].at[sender].set(own["charge_near"][sender] | fell)}
            own = {
                **own,
                "cache_by": jnp.where(hit, owners[most], own["cache_by"]).astype(jnp.int32),
                "cache_slot": jnp.where(hit, most, own["cache_slot"]).astype(jnp.int32),
            }
        if charges:
            lay, laid_at = charge["charge_state"] == LYING, charge["charge_at"] + self._rise[C4]
            laid_reach = shares[:slots, -lay.shape[0] :] > 0.0
            layer = jnp.arange(lay.shape[0]) % alive.shape[0]
        if loose:
            loose_shares = shares[:slots, first_loose : first_loose + alive.shape[0]]
        shares = shares[:slots, : alive.shape[0]]
        # Most ticks most slots have nothing to do, so a loop takes only those that have (`_busy`), in their order.
        if not launcher:
            launch_point = launch_origin = launch_armed = launch_speed = launch_body = flight = None
        if not flash:
            blind = stopped = None
        burning = None if fire["fire_start"] is None else (fire_due > 0.0).any(axis=-1)
        victims, damage = (None if x is None else jnp.zeros_like(x) for x in (victims, damage))

        def play(i: Any, loop: Any) -> Any:  # noqa: PLR0912, PLR0915
            """What the grenade of slot `i` does in this tick."""
            (
                (targets, count, state, blast_tick, hands_free_at, local, release, drop_tick, drop_at, drop_area),
                (land_point, land_release, land_air, press_at, land_row, land_item),
                (
                    launch_point,
                    launch_origin,
                    launch_armed,
                    launch_speed,
                    launch_body,
                    smoke_center,
                    smoke_until,
                    dust,
                    charge,
                    fire,
                    loose,
                ),
                (health, alive, damage, victims, kills, ignited, blast_from, blast_hit_tick, blast_rise),
                (punch, deaf, blind, stopped, bill),
            ) = loop
            charge, fire = dict(charge), dict(fire)
            kind, agent, target = own["command_kind"][i], own["command_agent"][i], targets[i]
            due = live & (command_tick[i] == tick) & (state[i] < 0)
            usable = due
            if self.features.fire:
                # A throw with no fixed target goes at the area of the nearest living enemy when it is due, and that
                # area stays its target: the fuse does not follow the enemy. With no enemy alive it is not made.
                enemy = alive & (self._team != self._team[agent])
                apart = jnp.where(enemy, jnp.linalg.norm(positions - positions[agent], axis=-1), jnp.inf)
                chosen = area[jnp.argmin(apart)]
                unset = due & (target < 0)
                target = jnp.where(unset, chosen, target)
                targets = targets.at[i].set(jnp.where(unset & enemy.any(), target, targets[i]))
                usable = due & (target >= 0) & (unset <= enemy.any())
            usable = usable & self._enabled[kind] & alive[agent] & (count[agent, kind] > 0)
            thrown = kind != LAUNCHER
            # A charge and a bundle have their own, shorter reach: the landing table alone knows it.
            in_throw = self._throw[lying[agent], area[agent], self._throw_target[target]]
            window = jnp.bool_(False)
            # A throw is level 0's: its flight, cook and fuse come from the landing table, for a player and for a
            # scripted command alike.
            players = self.policy_throws
            # The item of this throw, when the kit lists one, and the row of its values.
            item, impact, of = jnp.int32(-1), jnp.bool_(False), kind
            if land_item is not None:
                item = held_items(core["kit_items"][agent, kind], count[agent, kind])
                if launcher and "kit_launcher" in core:
                    used_next = launcher_in_use(core, agent, count[agent, kind])[0]
                    item = jnp.where(thrown, item, self._first_round + used_next)
                impact, of = self._contact_of(item), self._profile(kind, item)
                usable = usable & self._acts_on[of]
            if players:
                column = self._land_kind[jnp.minimum(kind, self._land_kind.shape[0] - 1)]
                entry = (lying[agent], area[agent], self._land_target[target], column)
                entry = self._contact_entry(entry, impact)
                times = self._bot_times(agent, kind, of, impact)
                earlier, shortest, _ = times
                reaches, lands_at, lands_after, release_after, blast_after, through = self._entry(
                    batch, core, entry, times, impact
                )
                # Panes that are gone open throws that the matrix, made with whole ones, does not have.
                window = reaches & ~self._land_valid[entry]
                # The table cooks a frag to its kind's fuse. Another fuse moves the blast, and the release with it, so
                # that the frag still goes off as it lands where the fuse is long enough.
                later = jnp.where(impact, 0, self._fuse[of] - self._fuse[kind])
                blast_after = blast_after + later
                cooked = jnp.clip(
                    blast_after - jnp.round(lands_after / TICK).astype(blast_after.dtype),
                    shortest,
                    round(MAX_COOK / TICK) + self._item_delay[of, 0],
                )
                release_after = jnp.where(later == 0, release_after, cooked)
                if self.uncooked:
                    plain = jnp.asarray(self.uncooked)[agent] & self._from_pin[kind] & ~impact
                    release_after = jnp.where(plain, shortest, release_after)
                    blast_after = jnp.where(plain, self._fuse_start[kind, 0] - earlier + self._fuse[of], blast_after)
                if "command_at" in own:
                    # The thrower chose the point and knows that the way is free: the table is not asked.
                    chosen_at = own["command_at"][i]
                    aimed = jnp.isfinite(chosen_at).all() & (kind != LAUNCHER)
                    timer = self._fuse_start[kind, 0] - earlier + self._fuse[of]
                    after = shortest + self._airborne(of, impact, chosen_at[3])
                    reaches, window = reaches | aimed, window | aimed
                    lands_at = jnp.where(aimed, chosen_at[:3], lands_at)
                    lands_after = jnp.where(aimed, chosen_at[3], lands_after)
                    release_after = jnp.where(aimed, shortest, release_after)
                    blast_after = jnp.where(aimed, jnp.where(self._from_pin[kind] & ~impact, timer, after), blast_after)
                    through = jnp.where(aimed, -1, through)
            used = usable & jnp.where(thrown & (kind != C4) & (kind != BUNDLE), in_throw | window, True)
            if players:
                used = used & jnp.where(thrown, reaches, True)
            if timing and local is not None and release is not None and drop_tick is not None:
                assert drop_at is not None
                assert drop_area is not None
                # The holder dies with the grenade armed in the hand: it drops and goes off on the rest of its fuse.
                # A grenade kept in the hand falls where its holder died, still on its cooked fuse.
                armed = live & (state[i] == PENDING) & thrown & (kind != C4) & (lost[agent] | ~alive[agent])
                held = armed & local[i]
                held = held & (drop_tick[i] < 0) & (blast_tick[i] > tick)
                drop_tick = drop_tick.at[i].set(jnp.where(held, tick, drop_tick[i]))
                dropped = armed & ~local[i] & (tick < release[i])
                local = local.at[i].set(local[i] | dropped)
                drop_tick = drop_tick.at[i].set(jnp.where(dropped, tick, drop_tick[i]))
                drop_at = drop_at.at[i].set(jnp.where(held | dropped, fell_at[agent], drop_at[i]))
                drop_area = drop_area.at[i].set(jnp.where(held | dropped, fell_in[agent], drop_area[i]))
                fuse_left = self._drop_fuse[kind if land_item is None else self._profile(kind, land_item[i])]
                blast_tick = blast_tick.at[i].set(jnp.where(dropped, tick + fuse_left, blast_tick[i]))
            count_used = used
            # The grenade is in the hand from the press until it leaves, or until it is put away again.
            hold = release_after if players else self._bot_times(agent, kind, of, impact)[1]
            if timing and local is not None and release is not None:
                under = own["command_under"][i]
                ordered = self._bot_times(agent, kind, of, impact, under)
                cooked_for = own["command_cook"][i] + self._item_delay[of, under.astype(jnp.int32)]
                hold = self._held(jnp.maximum(ordered[2], cooked_for), ordered)
                # Nothing times a frag that goes off on contact, so it cannot go off in the hand, and a switch away
                # leaves the throw as it is.
                from_pin = self._from_pin[kind] & ~impact
                cancel = (own["command_cancel"][i] != 0) & ~impact
                start = self._fuse_start[kind, under.astype(jnp.int32)] - ordered[0]
                detonation = tick + jnp.where(from_pin, start, hold) + self._fuse[of]
                if players:
                    hold = jnp.where(thrown, release_after, hold)
                    detonation = jnp.where(thrown, tick + blast_after, detonation)
                # The game refuses the switch away from a cookable grenade, so it stays in the hand and goes off.
                kept = used & thrown & cancel & ~self._cookable[kind]
                in_hand = thrown & ((cancel & self._cookable[kind]) | (from_pin & (tick + hold >= detonation)))
                count_used = used & ~kept
            free_at = (tick + hold).astype(jnp.float32) * TICK
            hands_free_at = hands_free_at.at[agent].set(jnp.where(used & thrown, free_at, hands_free_at[agent]))
            count = count.at[agent, kind].add(-count_used.astype(jnp.int32))
            distance = jnp.linalg.norm(self._centers[target] - positions[agent])
            # A launcher fires only at a target within its range; the round then flies and stops where it hits.
            in_reach = distance <= self._range
            lands = count_used & jnp.where(thrown, True, in_reach)
            state = state.at[i].set(jnp.where(due, jnp.where(lands, PENDING, NOTHING), state[i]))
            if land_item is not None:
                land_item = land_item.at[i].set(jnp.where(lands, item, land_item[i]))
                of = self._profile(kind, land_item[i])
            if timing and local is not None and release is not None:
                local = local.at[i].set(jnp.where(lands, in_hand, local[i]))
                release = release.at[i].set(jnp.where(lands, tick + hold, release[i]))
                fuse_at = jnp.where(thrown, detonation, tick + self._fuse[of])
            else:
                fuse_at = tick + self._fuse[of]
                if players:
                    fuse_at = jnp.where(thrown, tick + blast_after, fuse_at)
            if players:
                assert land_point is not None
                taken = lands & thrown
                assert land_release is not None
                assert land_air is not None
                assert press_at is not None
                land_point = land_point.at[i].set(jnp.where(taken, lands_at, land_point[i]))
                land_release = land_release.at[i].set(jnp.where(taken, tick + release_after, land_release[i]))
                land_air = land_air.at[i].set(jnp.where(taken, lands_after, land_air[i]))
                assert land_row is not None
                land_row = land_row.at[i].set(jnp.where(taken, through, land_row[i]))
                press_at = press_at.at[i].set(jnp.where(taken, positions[agent, :2], press_at[i]))
            if launcher:
                fires = lands & ~thrown
                assert flight is not None
                stop, point, where, armed, speed, met = flight
                launch_body = launch_body.at[i].set(jnp.where(fires, met, launch_body[i]))
                fuse_at = jnp.where(fires, tick + stop, fuse_at)
                target = jnp.where(fires, where, target)
                targets = targets.at[i].set(target)
                launch_point = launch_point.at[i].set(jnp.where(fires, point, launch_point[i]))
                eye = positions[agent] + jnp.asarray([0.0, 0.0, EYE_HEIGHT], positions.dtype)
                launch_origin = launch_origin.at[i].set(jnp.where(fires, eye, launch_origin[i]))
                launch_armed = launch_armed.at[i].set(jnp.where(fires, armed, launch_armed[i]))
                launch_speed = launch_speed.at[i].set(jnp.where(fires, speed, launch_speed[i]))
            blast_tick = blast_tick.at[i].set(jnp.where(lands, jnp.maximum(fuse_at, tick + 1), blast_tick[i]))
            row = i
            if loose:
                fresh = lands & (jnp.arange(alive.shape[0]) == i - self._static_slots)
                loose = {
                    "loose_left": jnp.where(fresh, self._holds[of], loose["loose_left"]),
                    "loose_by": jnp.where(fresh, -1, loose["loose_by"]),
                }
                # Whose blast it is, and the slot in whose record its victims stand.
                agent = jnp.where(lands, agent, owners[i])
                row = jnp.where(agent == own["command_agent"][i], i, self._static_slots + agent)

            goes_off = i == self.charge_slot if charges else jnp.zeros((), jnp.bool_)
            if charges:
                # The charge of a thrower who died is gone, in the hand or in the air.
                gone = ~goes_off & (state[i] == PENDING) & (kind == C4) & (lost[agent] | ~alive[agent])
                state = state.at[i].set(jnp.where(gone, NOTHING, state[i]))
            off = live & (state[i] == PENDING) & (blast_tick[i] == tick)
            state = state.at[i].set(jnp.where(off, GONE_OFF, state[i]))
            centre = spots[i]
            # A grenade that burns does nothing in water.
            act = self._acts[of]
            drowned = ((act == FIRE) | (act == INCENDIARY)) & (water.depth(jnp, self._water, centre) > 0.0)
            blasts = off & (goes_off | (blasting(jnp, act, self._radius) & ~drowned))
            if charges:
                lands_now = ~goes_off & off & (kind == C4)
                assert land_release is not None
                laid = {
                    "charge_state": LYING,
                    "charge_tick": jnp.maximum(land_release[i] + self._charge_times[of, 0], tick),
                    "charge_at": centre,
                    "charge_area": sources[i],
                    "charge_pane": -1,
                }
                charge |= _lay(charge, lands_now & (jnp.arange(alive.shape[0]) == agent), laid)
            if launcher:
                dud = off & (kind == LAUNCHER) & ~launch_armed[i]
                blasts = blasts & ~dud
                off = off & ~dud
                # It hurts the enemy that it hit, by its speed, and no teammate.
                met = dud & (jnp.arange(alive.shape[0]) == launch_body[i]) & alive & hurtable
                met = met & (self._team != self._team[agent])
                hurts = directhit.taken(self._touch_curve[of], launch_speed[i])
                dud_taken = jnp.where(met, jnp.minimum(hurts, health), 0.0)
                health = health - dud_taken
                dud_killed = met & (health <= 0.0)
                alive = alive & ~dud_killed
                kills = kills + dud_killed.sum().astype(jnp.int32)
                blast_from = jnp.where(met[:, None], launch_origin[i], blast_from)
                blast_hit_tick = jnp.where(met, tick, blast_hit_tick)
            else:
                dud_killed, dud_taken = jnp.zeros_like(alive), jnp.zeros_like(health)
            if charges:
                # The blast of an enemy or of the owner sets a charge off, however little of it arrives; a teammate's
                # does nothing.
                near = jnp.linalg.norm(laid_at - centre - self._rise[kind], axis=-1) < self._radius[of]
                foe = (self._team[layer] != self._team[agent]) | (layer == agent)
                jolted = blasts & laid_reach[i] & near & foe & lay & (charge["charge_state"] == LYING)
                charge["charge_state"] = jnp.where(jolted, HIT, charge["charge_state"])
                charge["charge_tick"] = jnp.where(jolted, tick + HIT_FUSE_TICKS, charge["charge_tick"])
            if loose:
                far = jnp.linalg.norm(loose_at - centre - self._rise[kind], axis=-1)
                far = far / jnp.maximum(self._radius[of], 1.0)
                # Burn damage sets nothing off (`ReactOther`).
                rocks = blasts & (act != FIRE) & (act != INCENDIARY) & rests & self._sets_off(agent)
                rocks = rocks & (blast_tick[self._static_slots :] > tick)
                hurt = self._damage[of] * jnp.maximum(1.0 - far, 0.0) * loose_shares[i] * rocks
                loose, blast_tick = self._set_off(loose, blast_tick, hurt, agent, loose_waits)
            away = jnp.linalg.norm(eyes - centre - self._rise[kind], axis=-1)
            falloff = away / jnp.maximum(self._radius[of], 1.0)
            # A protected agent takes nothing from another player's explosive, only from its own.
            open_to = hurtable | (jnp.arange(alive.shape[0]) == agent)
            factor = self._damage_factor(agent, in_spawn) * open_to
            strength = jnp.maximum(self._damage[of] * (1.0 - falloff), 0.0) * factor * shares[i]
            struck = blasts & (shares[i] > 0.0) & (falloff < 1.0) & alive & open_to
            owner, other = agent, jnp.bool_(False)
            if bill and local is not None and drop_tick is not None:
                fallen = local[i] & (drop_tick[i] >= 0) & (row == i)
                owner, other = supply.grenade_owner(core, self._team, agent, fallen)
            if damage is not None:
                # What the blast took: a death takes only the health the victim had left.
                damage = damage.at[row].add(jnp.where(struck, jnp.minimum(strength, health), dud_taken))
            health = jnp.where(struck, jnp.maximum(health - strength, 0.0), health)
            blast_from = jnp.where(struck[:, None], centre, blast_from)
            blast_hit_tick = jnp.where(struck, tick, blast_hit_tick)
            burns = (act == FIRE) | (act == INCENDIARY)
            punch = viewpunch.strongest(punch, viewpunch.blast_pitch(jnp.where(struck & ~burns, strength, 0.0)))
            deaf = deafness.after_blast(jnp, deaf, struck & self._deafens[of], tick)
            blast_rise = blast_rise + jnp.where(struck & ~burns, SUPPRESSION_RISE, 0.0)
            killed = struck & (health <= 0.0)
            kills = kills + killed.sum().astype(jnp.int32)
            bill = supply.note(bill, owner, jnp.where(struck, strength, 0.0), killed, alone=other)
            if victims is not None:
                victims = victims.at[row].set(victims[row] | killed | dud_killed)
            alive = alive & ~killed
            if fire["fire_start"] is not None:
                assert fire["fire_center"] is not None
                # The first hit of a fire grenade is burn damage too, so it sets a player alight.
                ignited = ignited + (struck & burns & (strength > 0.0))
                hurt, damaged, nearest, hits = self._burn(
                    fire,
                    i,
                    off & burns & ~drowned,
                    centre,
                    act,
                    of,
                    sources[i],
                    fire_due[i],
                    tick,
                    eyes,
                    fire_shares[i],
                    alive,
                    factor,
                )
                health = jnp.where(hurt, jnp.maximum(health - damaged, 0.0), health)
                # A burn hurts like a blast does: the hit direction points at the nearest fire that reached the victim.
                blast_from = jnp.where(hurt[:, None], nearest, blast_from)
                blast_hit_tick = jnp.where(hurt, tick, blast_hit_tick)
                ignited = ignited + hits
                burnt = hurt & (health <= 0.0)
                bill = supply.note(bill, owner, jnp.where(hurt, damaged, 0.0), burnt, alone=other)
                if bill:
                    lit = (struck & burns & (strength > 0.0)) | (hits > 0)
                    bill["lit_by"] = jnp.where(lit, owner, bill["lit_by"]).astype(jnp.int32)
                kills = kills + burnt.sum().astype(jnp.int32)
                if victims is not None:
                    victims = victims.at[row].set(victims[row] | burnt)
                alive = alive & ~burnt
            if flash:
                flashes = off & (kind == FLASH)
                dazzled = shares[i] * alive
                ears = jnp.linalg.norm(positions - centre, axis=-1)
                bang = tuple(column[of] for column in self._flash)
                deaf = deafness.after_flash(jnp, deaf, ears, flashes & (dazzled > 0.0), tick)
                late = self._flash_delay[of]
                after = flash_blinds(jnp, eyes, yaw, centre, dazzled, tick=tick, blind=blind, flash=bang, delay=late)
                stop = flash_stop_end(jnp, eyes, yaw, centre, dazzled, tick=tick, until=stopped, flash=bang)
                stopped = jnp.where(flashes, stop, stopped)
                rise = flash_rise(jnp, eyes, yaw, centre, dazzled > 0.0, radius=bang[0])
                blast_rise = blast_rise + jnp.where(flashes, rise, 0.0)
                blind = (
                    jnp.where(flashes, after[0], blind[0]),
                    jnp.where(flashes, after[1], blind[1]),
                    jnp.where(flashes, after[2], blind[2]),
                )
            if smoke_center is not None and smoke_until is not None:
                smokes = off & (act == SMOKE)
                # A free place, or that of the oldest cloud.
                at = jnp.argmin(smoke_until[: self._dust_first])
                smoke_center = smoke_center.at[at].set(jnp.where(smokes, centre, smoke_center[at]))
                smoke_until = smoke_until.at[at].set(jnp.where(smokes, tick + self._smoke_ticks + 1, smoke_until[at]))
                assert dust is not None
                # A charge raises its dust when it goes off, not when it lands.
                dusty = off & (self._dust[of] > 0) & (goes_off | (kind != C4))
                j = self._dust_first + jnp.argmin(smoke_until[self._dust_first :])
                smoke_center = smoke_center.at[j].set(jnp.where(dusty, centre, smoke_center[j]))
                smoke_until = smoke_until.at[j].set(jnp.where(dusty, tick + self._dust_ticks[of] + 1, smoke_until[j]))
                dust = dust.at[j].set(jnp.where(dusty, self._dust[of], dust[j]))
            return (
                (targets, count, state, blast_tick, hands_free_at, local, release, drop_tick, drop_at, drop_area),
                (land_point, land_release, land_air, press_at, land_row, land_item),
                (
                    launch_point,
                    launch_origin,
                    launch_armed,
                    launch_speed,
                    launch_body,
                    smoke_center,
                    smoke_until,
                    dust,
                    charge,
                    fire,
                    loose,
                ),
                (health, alive, damage, victims, kills, ignited, blast_from, blast_hit_tick, blast_rise),
                (punch, deaf, blind, stopped, bill),
            )

        def following(last: Any, loop: Any) -> Any:
            """The first slot after `last` with something to do (`slots`: none). A blast can have killed its holder."""
            (_, _, now, off_at, _, held, let_go, fell, *_), _, _, (_, living, *_), _ = loop
            works = self._busy(
                {**own, "command_state": now, "blast_tick": off_at, "command_tick": command_tick},
                None if held is None or let_go is None or fell is None else (held, let_go, fell),
                burning,
                live,
                lost | ~living,
                tick,
            )
            works = works & (jnp.arange(slots) > last)
            return jnp.where(works.any(), jnp.argmax(works), slots)

        def turn(at: Any) -> Any:
            i, loop = at
            # The types of the start hold in every pass.
            loop = jax.tree.map(lambda new, old: jax.lax.convert_element_type(new, old.dtype), play(i, loop), loop)
            return following(i, loop), loop

        begin = (
            (targets, count, state, blast_tick, hands_free_at, local, release, drop_tick, drop_at, drop_area),
            (land_point, land_release, land_air, press_at, land_row, land_item),
            (
                launch_point,
                launch_origin,
                launch_armed,
                launch_speed,
                launch_body,
                smoke_center,
                smoke_until,
                dust,
                charge,
                fire,
                loose,
            ),
            (health, alive, damage, victims, kills, ignited, blast_from, blast_hit_tick, blast_rise),
            (punch, deaf, blind, stopped, bill),
        )
        begin = jax.tree.map(lambda x: jax.lax.convert_element_type(x, x.dtype), begin)
        (
            (targets, count, state, blast_tick, hands_free_at, local, release, drop_tick, drop_at, drop_area),
            (land_point, land_release, land_air, press_at, land_row, land_item),
            (
                launch_point,
                launch_origin,
                launch_armed,
                launch_speed,
                launch_body,
                smoke_center,
                smoke_until,
                dust,
                charge,
                fire,
                loose,
            ),
            (health, alive, damage, victims, kills, ignited, blast_from, blast_hit_tick, blast_rise),
            (punch, deaf, blind, stopped, bill),
        ) = jax.lax.while_loop(lambda at: at[0] < slots, turn, (following(-1, begin), begin))[1]
        if self.policy_throws and victims is not None:
            victims = victims | felled
            damage = None if damage is None else damage + bruise
        if cache_lost is not None:
            # The cache that was destroyed in the last tick goes off, by whoever destroyed it.
            goes, origin = rows[-1][0][0], rows[-1][1][0]
            start, own_blast = origin + self._rise[self._cache_kind], jnp.arange(alive.shape[0]) == cache_by
            falloff = jnp.linalg.norm(eyes - start, axis=-1) / CACHE_BLAST_RADIUS
            reach, open_to = cache_shares[: alive.shape[0]], hurtable | own_blast
            factor = self._damage_factor(cache_by, in_spawn) * open_to
            strength = CACHE_BLAST_DAMAGE * jnp.maximum(1.0 - falloff, 0.0) * factor * reach
            struck = goes & (reach > 0.0) & (falloff < 1.0) & alive & open_to
            # The record of the grenade that destroyed it, unless its slot has another owner by now.
            still = struck & (own["command_agent"][cache_slot] == cache_by)
            if damage is not None:
                damage = damage.at[cache_slot].add(jnp.where(still, jnp.minimum(strength, health), 0.0))
            health = jnp.where(struck, jnp.maximum(health - strength, 0.0), health)
            blast_from = jnp.where(struck[:, None], origin, blast_from)
            blast_hit_tick = jnp.where(struck, tick, blast_hit_tick)
            punch = viewpunch.strongest(punch, viewpunch.blast_pitch(jnp.where(struck, strength, 0.0)))
            deaf = deafness.after_blast(jnp, deaf, struck, tick)
            blast_rise = blast_rise + jnp.where(struck, SUPPRESSION_RISE, 0.0)
            killed = struck & (health <= 0.0)
            kills = kills + killed.sum().astype(jnp.int32)
            bill = supply.note(bill, cache_by, jnp.where(struck, strength, 0.0), killed)
            if victims is not None:
                victims = victims.at[cache_slot].set(victims[cache_slot] | (killed & still))
            alive = alive & ~killed
            if loose:
                far = jnp.linalg.norm(loose_at - start, axis=-1) / CACHE_BLAST_RADIUS
                rocks = goes & rests & (blast_tick[self._static_slots :] > tick)
                rocks = rocks & self._sets_off(cache_by)
                hurt = CACHE_BLAST_DAMAGE * jnp.maximum(1.0 - far, 0.0) * rocks
                hurt = hurt * cache_shares[first_loose : first_loose + alive.shape[0]]
                loose, blast_tick = self._set_off(loose, blast_tick, hurt, cache_by, loose_waits)
            if charges:
                near = jnp.linalg.norm(laid_at - start, axis=-1) < CACHE_BLAST_RADIUS
                foe = (self._team[layer] != self._team[cache_by]) | (layer == cache_by)
                jolted = goes & (cache_shares[-lay.shape[0] :] > 0.0) & near & foe & lay
                jolted = jolted & (charge["charge_state"] == LYING)
                charge["charge_state"] = jnp.where(jolted, HIT, charge["charge_state"])
                charge["charge_tick"] = jnp.where(jolted, tick + HIT_FUSE_TICKS, charge["charge_tick"])
        if fire["fire_start"] is not None:
            core = self._sprinkle(core, fire, scorched, shaken, live, tick)
        flames = core.get("flame_until")
        if flames is not None and self.features.player_burn:
            before, living = health, alive
            health, alive, flames = self._burn_players(
                flames, core["prone"], ignited, health, alive, positions, live, tick, hurtable
            )
            if bill:
                bill = supply.note(bill, core["supply_lit_by"], before - health, living & ~alive)
        core = {**core, "alive": alive, "health": health, "explosive_count": count}
        if bill:
            core["supply_lit_by"] = jnp.where(bill["lit_by"] >= 0, bill["lit_by"], core["supply_lit_by"])
        core = supply.hit(core, self._team, bill, tick)
        if flames is not None:
            core["flame_until"] = flames
        core["blast_from"], core["blast_hit_tick"] = blast_from, blast_hit_tick
        core["hands_free_at"] = hands_free_at
        core["blast_strike_tick"] = jnp.where(blast_rise > 0.0, tick, core["blast_strike_tick"])
        core["blast_rise"] = jnp.where(blast_rise > 0.0, blast_rise, core["blast_rise"])
        core.update(zip(deafness.KEYS, deaf, strict=True))
        if "blast_punch" in core:
            core["blast_punch"] = punch
        if flash:
            core["view_yaw"], core["view_from"] = yaw, positions
            core["blind_peak"], core["blind_from"], core["blind_ticks"] = blind
            core["flashed_until"] = stopped
        for name, value in fire.items():
            if value is not None:
                core[name] = value
        if cache_lost is not None:
            core["cache_lost"] = cache_lost
        if launcher:
            own_launch = {
                "launch_point": launch_point,
                "launch_origin": launch_origin,
                "launch_armed": launch_armed,
                "launch_speed": launch_speed,
                "launch_body": launch_body,
                "last_position": positions,
                "command_tick": command_tick,
            }
        else:
            own_launch = {}
        if smoke_center is not None and smoke_until is not None:
            core["smoke_center"], core["smoke_until"], core["dust"] = smoke_center, smoke_until, dust
        own = {
            **own,
            "command_target": targets,
            "count": count,
            "command_state": state,
            "blast_tick": blast_tick,
            "blast_kills": kills,
            **own_launch,
        }
        own.update(loose)
        if charges:
            own.update(charge)
        if land_point is not None:
            own["land_point"], own["land_release"], own["land_air"] = land_point, land_release, land_air
            own["press_at"] = press_at
            own["land_row"] = land_row
            own["land_from"], own["land_late"] = land_from, land_late
            own["stood_at"] = jnp.where(alive[:, None], positions, jnp.nan)
            own["stood_in"] = area
        if land_item is not None:
            own["land_item"] = land_item
        if local is not None and release is not None:
            own["local"], own["release"] = local, release
            if drop_tick is not None:
                own["drop_tick"], own["drop_at"], own["drop_area"] = drop_tick, drop_at, drop_area
        if land_point is not None and "danger_at" in core:
            core.update(self._dangers(own, core, tick, land_point, land_release + own["land_late"], land_air, sources))
        if victims is not None:
            own["command_victims"] = victims
        if damage is not None:
            own["command_damage"] = damage
        return core, own


def blasting(xp: Any, kind: Any, radius: Any) -> Any:
    """Which kinds do damage at the end of their flight: not smoke and not a flash, not a charge (it lies until its
    trigger sets it off), and only with a radius. A fire kind does its first hit so, and then burns.
    `xp` is `numpy` or `jax.numpy`; `radius` is the table of the radius of each kind (a kind past its end has the
    last one's, as a device array reads it)."""
    reach = radius[xp.minimum(kind, radius.shape[0] - 1)]
    return (kind != SMOKE) & (kind != FLASH) & (kind != C4) & (reach > 0)


__all__ = ["JaxExplosives", "blasting"]
