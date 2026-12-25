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

import math  # noqa: F401
from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple  # noqa: F401

import jax  # noqa: F401
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    breakage,  # noqa: F401
    deafness,  # noqa: F401
    directhit,  # noqa: F401
    sprinklers,  # noqa: F401
    supply,  # noqa: F401
    throwtimes,  # noqa: F401
    turning,  # noqa: F401
    viewpunch,  # noqa: F401
    water,  # noqa: F401
    weapon_timings,  # noqa: F401
)
from mapgen.sim.agentspec import SimCoreError  # noqa: F401
from mapgen.sim.constants import FULL_HEALTH, TICK  # noqa: F401
from mapgen.sim.explosive_use import (
    ALL_KINDS,  # noqa: F401
    BUNDLE,  # noqa: F401
    C4,
    CHARGES,  # noqa: F401
    DANGERS,  # noqa: F401
    DUST_ROWS,  # noqa: F401
    EYE_HEIGHT,  # noqa: F401
    FIRE,  # noqa: F401
    FIRE_KINDS,
    FLASH,  # noqa: F401
    FRAG,  # noqa: F401
    GONE_OFF,  # noqa: F401
    INCENDIARY,  # noqa: F401
    LAUNCHER,  # noqa: F401
    NOTHING,  # noqa: F401
    PENDING,  # noqa: F401
    SMOKE,  # noqa: F401
    VIEW_MEMORY,  # noqa: F401
    WAITING,  # noqa: F401
    ExplosiveSettings,
    defer_launches,  # noqa: F401
    driven_yaw,  # noqa: F401
    dust_of,  # noqa: F401
    flash_blinds,  # noqa: F401
    flash_rise,  # noqa: F401
    flash_stop_end,  # noqa: F401
    remembered_view_point,  # noqa: F401
    stand_in_yaw,  # noqa: F401
    ticks,  # noqa: F401
    turned_view,  # noqa: F401
)
from mapgen.sim.explosives import LAND_HEIGHT  # noqa: F401
from mapgen.sim.fire import (
    FIRE_RING,  # noqa: F401
    FLAME_DAMAGE,  # noqa: F401
    FLAME_SECONDS,  # noqa: F401
    FLAME_TICK_SECONDS,  # noqa: F401
    SPREAD_RADIUS,  # noqa: F401
    SPREAD_SECONDS,  # noqa: F401
    FireValues,
    flame_places,  # noqa: F401
)
from mapgen.sim.firesight import value_rows  # noqa: F401
from mapgen.sim.flash import FLASH_DELAY, FLASH_RADIUS, FLASH_SECONDS_SHARE, USUAL_FLASH  # noqa: F401
from mapgen.sim.flashlines import flash_shares  # noqa: F401
from mapgen.sim.grenadeenv import (
    BLAST_RISE,  # noqa: F401
    BODY_SHARE,  # noqa: F401
    CHARGE,  # noqa: F401
    CHARGE_RELEASE,  # noqa: F401
    ENTITIES,  # noqa: F401
    FUSE_START,  # noqa: F401
    FUSE_STARTS,  # noqa: F401
    GRAVITIES,  # noqa: F401
    HIT_FUSE,  # noqa: F401
    LEAD_PASSES,  # noqa: F401
    MAX_COOK,  # noqa: F401
    MOLOTOV_RELEASE,  # noqa: F401
    PLANT_REACH,  # noqa: F401
    PLANT_READY,  # noqa: F401
    PLANT_SECONDS,  # noqa: F401
    RELEASE,  # noqa: F401
    RELEASES,  # noqa: F401
    REST_HEIGHT,  # noqa: F401
    SHAPES,  # noqa: F401
    STOCK_PRESS_SECONDS,  # noqa: F401
    TRIGGER_DRAW,  # noqa: F401
    press_seconds,  # noqa: F401
    throw_speeds,  # noqa: F401
)
from mapgen.sim.grenadetable import no_panes  # noqa: F401
from mapgen.sim.guns import BOT_PRIME_RATE, bot_team  # noqa: F401
from mapgen.sim.hullfield import STANCE_HEIGHTS, _boxes_solid, blast_lines, players_on_line  # noqa: F401
from mapgen.sim.jaxdrops import UseBox, finds_own, ray_box  # noqa: F401
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,  # noqa: F401
    PRONE_EYE_HEIGHT,  # noqa: F401
    STAND_EYE_HEIGHT,  # noqa: F401
    aim_noise,  # noqa: F401
    allowed_throws,  # noqa: F401
    idle_intents,  # noqa: F401
)
from mapgen.sim.jaxprotection import unshielded  # noqa: F401
from mapgen.sim.jaxresupply import friendly_factor, in_own_spawn_zone, spawn_zone_table  # noqa: F401
from mapgen.sim.jaxsuppression import BLAST_RISE as SUPPRESSION_RISE  # noqa: F401
from mapgen.sim.joined import host_table, shape_of  # noqa: F401
from mapgen.sim.launcher_flight import (
    KIT_LAUNCHERS,
    acts_as,
    area_grid,  # noqa: F401
    area_under,  # noqa: F401
    deafens,  # noqa: F401
    flight_times,  # noqa: F401
    kit_rounds,  # noqa: F401
    launcher_in_use,  # noqa: F401
)
from mapgen.sim.launchers import load_table
from mapgen.sim.mapshare import map_group, shared_arrays  # noqa: F401
from mapgen.sim.sightfield import RISE  # noqa: F401
from mapgen.sim.thrown import Touch, kind_of, thrown_names, values  # noqa: F401
from mapgen.sim.utilityorder import area_boxes  # noqa: F401

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

from mapgen.sim._jaxexplosives_blast import (
    _expl_burn,
    _expl_burn_players,
    _expl_busy,
    _expl_damage_factor,
    _expl_fire_due,
    _expl_fire_radius_now,
    _expl_heights,
    _expl_may_attack,
    _expl_meets,
    _expl_off_bodies,
    _expl_sprinkle,
    _expl_take_requests,
    _expl_tick,
    _expl_touches,
)
from mapgen.sim._jaxexplosives_tables import (
    _CONTACT_COLUMN,  # noqa: F401
    _CONTACT_SHIFT,  # noqa: F401
    _PITCHES,  # noqa: F401
    _TURNS,  # noqa: F401
    CACHE_BLAST_DAMAGE,  # noqa: F401
    CACHE_BLAST_RADIUS,  # noqa: F401
    CACHE_BOX,  # noqa: F401
    CACHE_FIRE_HALF_WIDTH,  # noqa: F401
    CACHE_MIDDLE,  # noqa: F401
    CHARGE_BOX,  # noqa: F401
    CHARGE_KEYS,  # noqa: F401
    DROP_SECONDS,  # noqa: F401
    HIT,  # noqa: F401
    HIT_FUSE_TICKS,  # noqa: F401
    LAUNCH_STREAM,  # noqa: F401
    LYING,  # noqa: F401
    NEVER_THREW,  # noqa: F401
    NO_CHARGE,  # noqa: F401
    OWNERLESS,  # noqa: F401
    OWNERLESS_SECONDS,  # noqa: F401
    PLANT_PICK,  # noqa: F401
    PLANT_READY_TICKS,  # noqa: F401
    PLANT_STEP,  # noqa: F401
    PLANT_TICKS,  # noqa: F401
    PLANT_WAYS,  # noqa: F401
    SECURITY_TEAM,  # noqa: F401
    SET_OFF,  # noqa: F401
    SET_OFF_DRAW,  # noqa: F401
    SET_OFF_SECONDS,  # noqa: F401
    SET_OFF_STREAM,  # noqa: F401
    SHIFT_REACH,  # noqa: F401
    SHIFT_STEPS,  # noqa: F401
    SMOKE_PLACES,  # noqa: F401
    TICK_MS,  # noqa: F401
    TOUCH_STREAM,  # noqa: F401
    TRIGGER_DRAW_TICKS,  # noqa: F401
    ItemTimes,  # noqa: F401
    ItemValues,
    _both_stances,  # noqa: F401
    _can_lay,  # noqa: F401
    _expl_airborne,
    _expl_bot_times,
    _expl_breaks,
    _expl_cache_loss,
    _expl_cache_points,
    _expl_cache_row,
    _expl_carry,
    _expl_contact_entry,
    _expl_contact_of,
    _expl_dangers,
    _expl_entry,
    _expl_held,
    _expl_landing_arrays,
    _expl_leave,
    _expl_no_dangers,
    _expl_open_lines,
    _expl_order_near,
    _expl_others_throw_through,
    _expl_past_boards,
    _expl_plant_and_take_back,
    _expl_profile,
    _expl_rests,
    _expl_set_off,
    _expl_sets_off,
    _expl_setup,
    _expl_shares,
    _expl_shift,
    _expl_surfaces,
    _expl_through_arrays,
    _expl_throw_arrays,
    _expl_timing_columns,
    _expl_trigger,
    _expl_windows,
    _expl_with_policy_slots,
    _expl_with_victims,
    _hands,  # noqa: F401
    _lay,  # noqa: F401
    _next_charge,  # noqa: F401
    blasting,
    held_items,  # noqa: F401
    item_times,  # noqa: F401
)


class JaxExplosives(ExplosiveSettings):
    """The explosives hook of the JAX core; it takes the arguments of `ExplosiveSettings`.

    With `policy_throws`, the hook also carries out the throws a learned policy asks for
    (`mapgen.sim.jaxbatch.JaxPolicies` publishes them): each agent has one extra command slot, and a request
    for a kind the agent holds, on an area of the map, fills it in the tick it is made, unless the agent's
    last throw is still in the air. The throw then follows the rules of any command. A request the agent
    cannot make (`mapgen.sim.jaxmotor.allowed_throws`) does nothing and uses nothing."""

    _throw_reach: dict[int, np.ndarray[Any, Any]]
    _land_valid: Any
    _land_kind: Any
    _land_target: Any
    _area_index: Any
    _static_slots: int
    _damage: Any
    _flight: Any
    _sight: Any
    _fire_ticks: Any
    _fire_spread: Any
    _fire_start_radius: Any
    _fire_radius: Any
    window_throws: Any
    _throw: Any
    _throw_target: Any
    _land_air: Any
    _holds: Any
    _blast: Any
    _rise: Any
    _spawn_zone: Any
    _centers: Any
    _sprinklers: Any
    _radius: Any
    _penetration: Any
    _fuse: Any
    _throw_speeds: Any
    has_cache: bool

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
        return _expl_landing_arrays(self, batch)

    def _through_arrays(self, batch: JaxBatch, standing: Any, lying: Any) -> None:
        return _expl_through_arrays(self, batch, standing, lying)

    def _others_throw_through(self, batch: JaxBatch) -> bool:
        return _expl_others_throw_through(self, batch)

    def _windows(self, standing: Any, rows: dict[str, Any], panes: Any) -> tuple[Any, Any, Any] | None:
        return _expl_windows(self, standing, rows, panes)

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
        return _expl_contact_of(self, items)

    def _profile(self, kinds: Any, items: Any) -> Any:
        return _expl_profile(self, kinds, items)

    def _contact_entry(self, entry: Any, impact: Any) -> Any:
        return _expl_contact_entry(self, entry, impact)

    def _bot_times(self, agent: Any, kind: Any, of: Any, impact: Any, under: Any = False) -> tuple[Any, Any, Any]:
        return _expl_bot_times(self, agent, kind, of, impact, under)

    def _airborne(self, of: Any, impact: Any, seconds: Any) -> Any:
        return _expl_airborne(self, of, impact, seconds)

    @staticmethod
    def _held(release: Any, times: tuple[Any, Any, Any]) -> Any:
        return _expl_held(release, times)

    def _entry(
        self, batch: JaxBatch, core: State, entry: Any, times: tuple[Any, Any, Any], impact: Any = False
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        return _expl_entry(self, batch, core, entry, times, impact)

    def _shift(self, batch: JaxBatch, point: Any, area: Any, shift: Any) -> tuple[Any, Any]:
        return _expl_shift(self, batch, point, area, shift)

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
        return _expl_leave(self, batch, own, core, leaves, lying, blast_tick, tick, velocity)

    def _carry(  # noqa: PLR0917 - the pieces of one call
        self, batch: JaxBatch, leaves: Any, points: Any, targets: Any, carried: Any, chosen: Any
    ) -> tuple[Any, Any]:
        return _expl_carry(self, batch, leaves, points, targets, carried, chosen)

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
        return _expl_trigger(self, batch, core, own, lost, tick)

    def _surfaces(self, batch: JaxBatch, core: State, eyes: Any, ways: Any) -> tuple[Any, Any, Any, Any]:
        return _expl_surfaces(self, batch, core, eyes, ways)

    def _plant_and_take_back(
        self, batch: JaxBatch, core: State, own: State, charge: State, *, count: Any, tick: Any
    ) -> tuple[State, State, State, Any, Any]:
        return _expl_plant_and_take_back(self, batch, core, own, charge, count=count, tick=tick)

    def _no_dangers(self, rounds: int, agents: int) -> dict[str, Any]:
        return _expl_no_dangers(self, rounds, agents)

    def _rests(self, own: State, release: Any, air: Any, tick: Any) -> Any:
        return _expl_rests(self, own, release, air, tick)

    def _sets_off(self, by: Any) -> Any:
        return _expl_sets_off(self, by)

    def _set_off(self, loose: State, blast_tick: Any, hurt: Any, by: Any, waits: Any) -> tuple[State, Any]:
        return _expl_set_off(self, loose, blast_tick, hurt, by, waits)

    def _dangers(  # noqa: PLR0917
        self, own: State, core: State, tick: Any, points: Any, release: Any, air: Any, sources: Any
    ) -> State:
        return _expl_dangers(self, own, core, tick, points, release, air, sources)

    @staticmethod
    def _past_boards(batch: JaxBatch, core: State, field: tuple[Any, Any]) -> Callable[[Any, Any], Any]:
        # A line past a broken board is read a box higher, as `blast_lines` does, for the floor under the blast.
        return _expl_past_boards(batch, core, field)

    def _open_lines(  # noqa: PLR0917
        self, batch: JaxBatch, core: State, kind: Any, source: Any, start: Any, ends: Any, areas: Any
    ) -> tuple[Any, Any]:
        return _expl_open_lines(self, batch, core, kind, source, start, ends, areas)

    def kill_distance(self) -> float:
        """How far from a charge an eye may be for its blast to kill an unarmoured player with full health."""
        damage, radius = float(self._damage[C4]), float(self._radius[C4])
        return radius * (1.0 - FULL_HEALTH / damage) if damage > FULL_HEALTH else 0.0

    def _order_near(  # noqa: PLR0917
        self, batch: JaxBatch, core: State, goes: Any, centre: Any, source: Any, wanted: Any
    ) -> Any:
        return _expl_order_near(self, batch, core, goes, centre, source, wanted)

    def _shares(  # noqa: PLR0917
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
        return _expl_shares(self, batch, needed, points, kinds, sources, core, charge, profiles, loose)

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
        return _expl_breaks(self, batch, core, own, blasts, spots, kinds, thrown, tick, of)

    def _cache_points(self, start: Any, half_width: float = 0.0) -> Any:
        return _expl_cache_points(self, start, half_width)

    def _cache_loss(self, start: Any, radius: Any, damage: Any, shares: Any, half_width: float = 0.0) -> Any:
        return _expl_cache_loss(self, start, radius, damage, shares, half_width)

    def _cache_row(self, core: State) -> tuple[Any, Any, Any, Any]:
        return _expl_cache_row(self, core)

    def _throw_arrays(self, batch: JaxBatch, n: int) -> None:
        return _expl_throw_arrays(self, batch, n)

    def setup(self, batch: JaxBatch) -> State:
        return _expl_setup(self, batch)

    @staticmethod
    def _timing_columns(shape: tuple[int, ...]) -> State:
        return _expl_timing_columns(shape)

    def _with_victims(self, table: State, agents: int) -> State:
        return _expl_with_victims(self, table, agents)

    @staticmethod
    def _with_policy_slots(table: State, agents: int, *, charges: bool = False) -> State:
        return _expl_with_policy_slots(table, agents, charges=charges)

    def _touches(self, flies: Any, own: State, throws: tuple[Any, ...], core: State, tick: Any) -> tuple[Any, Any, Any]:
        return _expl_touches(self, flies, own, throws, core, tick)

    def _off_bodies(self, batch: JaxBatch, core: State, stops: Any, flights: tuple[Any, ...], key: Any) -> Any:
        return _expl_off_bodies(self, batch, core, stops, flights, key)

    @staticmethod
    def _heights(core: State) -> Any:
        return _expl_heights(core)

    def _meets(self, core: State, shooter: Any, eye: Any, values: Any, flown: tuple[Any, ...]) -> tuple[Any, ...]:
        return _expl_meets(self, core, shooter, eye, values, flown)

    def _busy(self, own: State, hand: Any, burning: Any, live: Any, dead: Any, tick: Any) -> Any:  # noqa: PLR0917
        return _expl_busy(self, own, hand, burning, live, dead, tick)

    def _damage_factor(self, thrower: Any, in_spawn: Any) -> Any:
        return _expl_damage_factor(self, thrower, in_spawn)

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
        return _expl_burn(self, fire, i, starts, centre, kind, row, source, due, tick, eyes, shares, alive, factor)

    def _sprinkle(  # noqa: PLR0917 - one tick of the sprinklers
        self, core: State, fire: dict[str, Any], burnt: Any, struck: Any, live: Any, tick: Any
    ) -> State:
        return _expl_sprinkle(self, core, fire, burnt, struck, live, tick)

    def _fire_due(self, start: Any, kinds: Any, tick: Any) -> Any:
        return _expl_fire_due(self, start, kinds, tick)

    def _fire_radius_now(self, kinds: Any, since: Any) -> Any:
        return _expl_fire_radius_now(self, kinds, since)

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
        return _expl_burn_players(self, until, prone, ignited, health, alive, positions, live, tick, hurtable)

    @staticmethod
    def _may_attack(core: State) -> Any:
        return _expl_may_attack(core)

    def _take_requests(self, core: State, own: State, tick: Any) -> State:
        return _expl_take_requests(self, core, own, tick)

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        return _expl_tick(self, batch, core, own, sight=sight, key=key, tick=tick)


__all__ = ["JaxExplosives", "blasting"]
