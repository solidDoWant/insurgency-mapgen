"""Level 0 under level 1: the stateful level-0 interface and the order latency.

Level 1 gives each of its bots an `mapgen.sim.level0order.Order` every decision step. Level 0 carries it out: a
`Level0` is a function `(params, carry, Level0Input, Order) -> (IntentArrays, carry)`. The output is the motor-level
`mapgen.sim.jaxmotor.IntentArrays` (move point, view change, fire, primitive, side, lean, crouch, reload, throw).
The carry is level 0's own memory between steps; a level 0 with no memory keeps `()`. `under_order_rules` puts a
level 0 behind the conflict rules of `mapgen.sim.level0order`: it resolves each order before level 0 sees it, and
its carry (`Level0Carry`) adds the last applied order, the primitive's start, the actions under way and the
conflict flag and row to level 0's own.

`scripted_level0` passes the order through. `frozen_level0` holds a level 0's parameters fixed, so no gradient
reaches them, and keeps the carry.

Orders reach level 0 late, as they do live: `latency_steps` turns `Level1Config.order_latency` into level-0 steps
(each bot waits the whole steps below or above, `waits_less`, so the mean delay is right), and `delayed_order` keeps the
orders still on their way in a queue the caller holds.

`Level0Hook` moves the bots of a `mapgen.sim.jaxbatch.JaxBatch` through the motor. It wraps the batch's policy
hook. After the policies decide, it reads each learner's order from its team state (the `order` field the team
keeps) and calls level 0 on it. The bots of the scripted teams get the scripted level 0's order instead: go to the
next area of the walk their policy chose, look at the enemy they see and fire. Every bot is then moved and turned
with `mapgen.sim.jaxmotor.motor_step`, against the hull field and its enemies (`hullfield.players_move`), and its
position is written into the batch state. The batch never walks these bots (``motor_driven`` in the core state), and
their rounds leave only when their level 0 fires (``fire_hold``).

`learned_level0` is a level 0 with parameters: a network `apply(params, own, order)` reads `level0_features` and
gives the outputs of the level-0 trainer's network, decoded as the trainer decodes them (both from
`mapgen.sim.level0io`, so the network reads and writes here what it trained on). The move, the view change and the
choices come from it; the order's speed, aim, throw and pickup pass through.

The functions of a level 0 work on one bot's arrays (no leading axis); `jax.vmap` plays them over bots.
"""

from __future__ import annotations

import hashlib  # noqa: F401
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass  # noqa: F401
from functools import cache  # noqa: F401
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer  # noqa: F401

from mapgen.model.navgraph import JUMP_HEIGHT, STEP_HEIGHT  # noqa: F401
from mapgen.sim import (
    bipod,  # noqa: F401
    breakage,  # noqa: F401
    gunaim,
    habits,  # noqa: F401
    jumping,
    kit_values,
    leaning,  # noqa: F401
    level0io,  # noqa: F401
    level0launcher,
    level0recoil,
    speedfactors,
    stamina,  # noqa: F401
    viewpunch,  # noqa: F401
    wallslide,  # noqa: F401
    water,
    weightmotion,
)
from mapgen.sim import rays as ray_ring
from mapgen.sim.armour import group_factor  # noqa: F401
from mapgen.sim.bullet_damage import HIT_GROUPS  # noqa: F401
from mapgen.sim.constants import TICK
from mapgen.sim.doors import walk_through
from mapgen.sim.explosive_use import VIEW_MEMORY, positions_to, remembered_view_point  # noqa: F401
from mapgen.sim.guns import BOT_DRAW_RATE, GUNS, MELEE_CLASS, bot_team  # noqa: F401
from mapgen.sim.hullfield import (
    STANCE_HEIGHTS,  # noqa: F401
    HullField,
    body_fits,  # noqa: F401
    fall_step,  # noqa: F401
    players_fall,  # noqa: F401
    players_move,  # noqa: F401
)
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, State, as_held, peek
from mapgen.sim.jaxbullets import once
from mapgen.sim.jaxdrops import PICKUP_RANGE  # noqa: F401
from mapgen.sim.jaxmotor import (
    AIM_AGENT,  # noqa: F401
    AIM_NONE,  # noqa: F401
    FIRE_WEAPON,  # noqa: F401
    HEAD_TICKS,
    NO_PRIMITIVE,  # noqa: F401
    PEEK_HOLD,  # noqa: F401
    PIE_CORNER,  # noqa: F401
    RAISE_SECONDS,  # noqa: F401
    SLACK,  # noqa: F401
    STAND_EYE_HEIGHT,
    IntentArrays,
    MotorState,
    body_stance,
    body_yaw,
    clamp_view,
    command,  # noqa: F401
    has_reacted,  # noqa: F401
    idle_intents,
    lagged_point,  # noqa: F401
    look_at,  # noqa: F401
    low_stance,  # noqa: F401
    motor_state,
    motor_step,
    slide_met,  # noqa: F401
    stamina_spent,
    standing_on_ladder,
    still_slides,  # noqa: F401
    view_owned,
    with_jump,
    with_stamina,  # noqa: F401
)
from mapgen.sim.jaxstock import SUPPRESS_WIDE  # noqa: F401
from mapgen.sim.joined import whole
from mapgen.sim.jumplinks import RUN_BACK, TAKE_OFF_ROOM, JumpEdge  # noqa: F401
from mapgen.sim.keepapart import push_of, pushed  # noqa: F401
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, acts_as, launcher_in_use  # noqa: F401
from mapgen.sim.launchers import load_table  # noqa: F401
from mapgen.sim.level0env import (
    DEFAULT_RAY_STEP,
    WEAPON_HALF_WIDTH,  # noqa: F401
    EpisodeLadders,  # noqa: F401
    _with_bipod,
    _with_crouch,
    _with_lean,
    _with_sights,
    _with_weapon_lowering,
    climb_on_ladders,  # noqa: F401
    eye_height,  # noqa: F401
    is_crouched,
    is_prone,
    ladder_face_directions,  # noqa: F401
    leaned_points,
    on_the_ladder,  # noqa: F401
)
from mapgen.sim.level0guns import ROUNDS_PER_STEP
from mapgen.sim.level0io import (
    ACTION,  # noqa: F401
    OWN_ARMOUR_FEATURES,
    SIGHTINGS,
    Level0Input,
    action_intents,  # noqa: F401
    level0_features,
    lookahead_input,
    next_link_input,  # noqa: F401
    see,  # noqa: F401
    server_input,
    skill_input,
)
from mapgen.sim.level0order import (
    DRAW_SECONDS,
    KEPT,  # noqa: F401
    PICKUP_DONE,  # noqa: F401
    PICKUP_NONE,
    PICKUP_NOT_FOUND,  # noqa: F401
    PICKUP_UNDER_WAY,  # noqa: F401
    RELOAD_IN_SPRINT,  # noqa: F401
    ChargePlaces,
    Order,
    fire_flags,  # noqa: F401
    held_by_bipod,
    may_walk,  # noqa: F401
    order_context,  # noqa: F401
    order_from_intents,  # noqa: F401
    resolve,  # noqa: F401
    row_21,  # noqa: F401
    row_23,  # noqa: F401
    row_24,  # noqa: F401
    row_25,  # noqa: F401
    row_26,  # noqa: F401
    row_one_hot,  # noqa: F401
    same_primitive,  # noqa: F401
    sights_wanted,  # noqa: F401
    sprint_just_released,  # noqa: F401
    to_intents,  # noqa: F401
    with_charge,  # noqa: F401
    with_use,  # noqa: F401
)
from mapgen.sim.level0orderinput import with_area_move_point  # noqa: F401
from mapgen.sim.map import LADDER_REACH, SimMap  # noqa: F401
from mapgen.sim.mapshare import by_map, fields_with, gates_of_one_size, hull_grid_of, map_arrays, room  # noqa: F401
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED  # noqa: F401
from mapgen.sim.policy import STANCES, TeamOrders  # noqa: F401
from mapgen.sim.settings import DEFAULT_KNOBS, GAME_VALUES, Level0Knobs, PlayValues
from mapgen.sim.sightfield import SightFieldError, grid_of, line_clear  # noqa: F401
from mapgen.sim.stuckguard import guard_state, guard_step, recovery_direction

if TYPE_CHECKING:
    from mapgen.sim.kit_draw import DrawnGun

# The outputs of a learned level 0: the level-0 trainer's action without the lean and crouch choices

from mapgen.sim._level0hook_helpers import (
    DEFAULT_WEAPON,
    LATENCY_STREAM,  # noqa: F401
    LEARNED_ACTION,
    LINED_UP,  # noqa: F401
    MOTOR_STREAM,
    ON_AREA,  # noqa: F401
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_LEAVES,
    PICKUP_POINT,
    PUNCH_STREAM,  # noqa: F401
    RECOIL_STREAM,
    RECOVERY_REACH,
    RUN_ASIDE,  # noqa: F401
    RUN_GAIN,  # noqa: F401
    RUN_UP,  # noqa: F401
    SEARCH_RADIUS,
    SEARCH_SECONDS,
    TAKE_OFF_PACE,  # noqa: F401
    JumpLinks,  # noqa: F401
    Level0,
    Level0Carry,
    Level0Switches,
    _aim_of_launcher,
    _crouched,
    _Frozen,  # noqa: F401
    _gates_of_all,  # noqa: F401
    _Hand,  # noqa: F401
    _idle_order,
    _joined,
    _jump_tables,
    _ladder_aims,  # noqa: F401
    _ladder_tables,
    _launcher_vector,
    _leaf_key,  # noqa: F401
    _of_kit,
    _one_recoil,
    _order_of,  # noqa: F401
    _passage_of,  # noqa: F401
    _recoil_of,  # noqa: F401
    _Ruled,  # noqa: F401
    _Same,  # noqa: F401
    _Search,
    _stack,
    _stat_vector,  # noqa: F401
    _steady_aim,
    _switch_of,
    _Walls,
    _walls_of,
    _with_weight,
    armour_class_of,
    delayed_order,
    frozen_level0,
    gun_down,
    gun_recoils,
    gun_vectors,
    latency_steps,
    learned_carry,
    learned_intents,
    learned_level0,
    level0_carry,
    on_nav,  # noqa: F401
    order_queue,
    own_rays,
    pickup_progress,
    rooms_of,  # noqa: F401
    scripted_level0,
    scripted_pickup,  # noqa: F401
    under_order_rules,
    waits_less,
)
from mapgen.sim._level0hook_motion import (
    _hook_bipod_in_hand,
    _hook_bipod_seconds,
    _hook_bipod_surface,
    _hook_body_fits,
    _hook_charge_places,
    _hook_climb,
    _hook_draw_included,
    _hook_drawn_state,
    _hook_eye_offset,
    _hook_fall,
    _hook_fire_places,
    _hook_flight,
    _hook_habits_of,
    _hook_hands,
    _hook_hull_move,
    _hook_jump_orders,
    _hook_kept_apart,
    _hook_land,
    _hook_launch,
    _hook_launcher_inputs,
    _hook_lean_blocked,
    _hook_lookaheads,
    _hook_mates_of_stock_bots,
    _hook_nav_floor,
    _hook_nav_over,
    _hook_nav_wall,
    _hook_nav_way,
    _hook_next_links,
    _hook_no_throw_runs,
    _hook_on_ladder,
    _hook_orders,
    _hook_places_to_look,
    _hook_players_move,
    _hook_points_there,
    _hook_punched,
    _hook_reloads,
    _hook_renew,
    _hook_renewed_hands,
    _hook_requests,
    _hook_route_inputs,
    _hook_route_intents,
    _hook_scripted_pickups,
    _hook_shot_error,
    _hook_sightings,
    _hook_sights_asked,
    _hook_sights_ready,
    _hook_sights_state,
    _hook_slides_met,
    _hook_still_reacts,
    _hook_taught,
    _hook_wall_ahead,
    _hook_with_charges,
    _hook_with_move_points,
)


def learner_input(
    motors: MotorState,
    velocity: Any,
    rays: Any,
    now: Any,
    *,
    ammo_estimate: Any,
    reloading: Any,
    round_by_round: Any,
    throw_point: Any,
    draw_seconds: Any,
    picked_kind: Any = None,
    own_weapon: Any = None,
    own_armour: Any = None,
    own_weight: Any = None,
    fire_mode: Any = None,
    habit: Mapping[str, Any] | None = None,
) -> Level0Input:
    """The `Level0Input` of a batch of learners from their motors (place, view, stance, sprint time and weapon
    raise), their velocity, their ray rings, the time `now` and their gun. The stance is `level0env.is_crouched`, the
    rule level 0's own environment reads. A draw time of 0 (not measured) reads `DRAW_SECONDS`. `picked_kind` is the
    kind of the item each bot's use took at the last tick (None with no drops). `habit` holds each bot's habits by name
    (None: all 1), which its input gives with its motor's knobs. The lookahead says the order has no
    further point; the hook sets it from the order (`Level0Hook._lookaheads`)."""
    batch = motors.position.shape[:-1]
    now = jnp.broadcast_to(jnp.asarray(now, jnp.float32), batch)
    ready = jnp.ones(batch, jnp.bool_) if motors.weapon_ready_at is None else motors.weapon_ready_at <= now
    draw = jnp.asarray(draw_seconds, jnp.float32)
    return Level0Input(
        position=motors.position,
        view=jnp.stack([motors.yaw, motors.pitch], axis=-1),
        velocity=velocity,
        crouched=jnp.broadcast_to(is_crouched(motors), batch),
        prone=jnp.broadcast_to(is_prone(motors), batch),
        ammo_estimate=ammo_estimate,
        reloading=reloading,
        weapon_ready=ready,
        rays=rays,
        now=now,
        sprint_time=motors.sprint_time,
        round_by_round=round_by_round,
        throw_point=jnp.asarray(throw_point, jnp.float32),
        draw_seconds=jnp.where(draw > 0, draw, jnp.float32(DRAW_SECONDS)),
        picked_kind=picked_kind,
        own_weapon=own_weapon,
        own_armour=own_armour,
        own_weight=own_weight,
        bipod_down=None if motors.bipod_stance is None else motors.bipod_stance >= 0,
        sights=motors.sights,
        gun_off=None if motors.gun is None else motors.gun.off,
        breath=None if motors.gun is None else gunaim.breath_seen(motors.gun),
        fire_mode=fire_mode,
        skill=skill_input(motors, habit or {}),
        lookahead=lookahead_input(motors.position, motors.position, jnp.zeros(batch, jnp.bool_)),
    )


class Level0Hook:
    """A JAX hook that wraps `policies` and plays `level0` (a frozen level 0: `(carry, input, order) -> (intents,
    carry)`) for the players of `team` (one team, or several that share the level 0) through the motor, and the
    scripted level 0 for the players of `scripted_teams`: each goes to the next area of the walk its policy chose
    (`route_intents`). With `level0` None no team is learned. Enemies block each other as the engine's players do
    (`hullfield.players_move`).

    `carry` is one bot's carry before the first step; `latency` the level-0 steps a learner's order waits on average
    (`latency_steps`, `waits_less`); `knobs` the level-0 knobs of each agent of the batch, by agent index (reaction,
    aim spread, tracking lag and turn rate of its motor); `rays` the slots of the ray ring in the input, cast on
    `field` (the hull field of the map; without one the ring reads open space, see `own_rays`). `switches` are the
    switches of level 0's own environment it was trained with (`Level0Switches`): its motor leans, has an eye that
    follows its stance and lowers its weapon as there; `slides` lets its slide intent through (the stage's `slide`
    feature); `ray_refresh`, `ray_step` and `ray_crouch` are the ring settings of level 0's environment.
    `gun_catalogue` names the gun of each row of the engagement's catalogue (`mapgen.sim.jaxbatch.JaxEngagement`),
    the agents' own guns first: the recoil and the weapon input of a learner are those of the gun in its hand
    (``gun_row`` of the core state), also after a switch or a pickup."""

    def __init__(
        self,
        policies: JaxPolicies,
        team: int | Sequence[int],
        level0: Callable[[Any, Level0Input, Order], tuple[IntentArrays, Any]] | None,
        carry: Any,
        *,
        scripted_teams: Sequence[int] = (),
        latency: float,
        knobs: Sequence[Level0Knobs] = (),
        rays: int = 0,
        field: HullField | None = None,
        switches: Level0Switches | None = None,
        slides: bool = False,
        jumps: bool = False,
        jump_orders: bool = False,
        ray_step: float = DEFAULT_RAY_STEP,
        ray_crouch: bool = False,
        ray_refresh: int = ray_ring.REFRESH,
        pickups: bool = False,
        gun_catalogue: Sequence[str | DrawnGun] = (),
        sights: bool = False,
        launcher: str | None = None,
    ) -> None:
        # The launcher that the learners play themselves (`mapgen.sim.level0launcher`), a row of the launcher table.
        self.launcher: level0launcher.Times | None = None
        self.launcher_vector: Any = None
        if launcher is not None and level0 is not None and switches is not None and switches.launcher:
            self.launcher = level0launcher.times_of(launcher)
            self._kit_times = level0launcher.kit_times()
            self._holsters, self._draws = once(
                gun_catalogue,
                "holsters",
                lambda: tuple(
                    jnp.asarray(column, jnp.float32)
                    for column in zip(*([_switch_of(gun) for gun in gun_catalogue] or [(0.0, 0.0)]), strict=True)
                ),
            )
            if switches.loadout_guns is not None:
                columns = switches.loadout_guns, switches.loadout_bursts
                self.launcher_vector = _launcher_vector(launcher, *columns)
                self._kit_vectors = jnp.stack([_launcher_vector(row, *columns) for row in KIT_LAUNCHERS])
        self._launcher_row = launcher
        self.pickups = pickups
        self.sights = sights
        self.gun_catalogue = tuple(gun_catalogue)
        self.gun_vectors: Any = None
        # What a bot with the kit of each gun carries (`weightmotion.weight_input`), when level 0 reads its own weight.
        self.gun_weights: Any = None
        if switches is not None and switches.own_weight:
            if not gun_catalogue:
                raise ValueError("level 0 reads its own weight, so it needs the gun catalogue")

            def weights() -> Any:
                kit = kit_values.load()
                carried = [kit_values.carried_weight(kit, w if isinstance(w, str) else w.weapon) for w in gun_catalogue]
                return jnp.asarray(carried, jnp.float32) / weightmotion.MAX_WEIGHT

            self.gun_weights = once(gun_catalogue, "carried", weights)
        # The recoil of each gun (`mapgen.sim.level0recoil`): a learner fires the rounds of the gun in its hand, and the
        # engagement's count of them kicks its view, as in level 0's own environment. A learner stands for a puppet, so
        # its aim punch turns no bullet and the engagement's `aim_punch` stays 0.
        self.recoil_tables: Any = None
        # Whether the guns of the learners point beside their views.
        self._gun_aim = level0 is not None and bool(gun_catalogue) and switches is not None and switches.gun_aim
        self._launcher_aim = None if launcher is None or not self._gun_aim else _aim_of_launcher(launcher)
        if self._launcher_aim is not None:
            of_kits = map(_aim_of_launcher, KIT_LAUNCHERS)
            self._kit_launcher_aim = jax.tree.map(lambda *rows: jnp.stack(rows), *of_kits)
        self._stock_mates: Any = None
        if level0 is not None and gun_catalogue:
            self.recoil_tables = once(
                gun_catalogue, f"recoils {self._gun_aim}", lambda: gun_recoils(gun_catalogue, self._gun_aim)
            )
        if switches is not None and switches.loadout_guns is not None:
            if not gun_catalogue:
                raise ValueError("level 0 reads the stat vector of its own weapon, so it needs the gun catalogue")
            read = (switches.loadout_guns, switches.loadout_bursts, switches.loadout_drawn)
            self.gun_vectors = once(
                gun_catalogue, f"vectors {read}", lambda: jnp.asarray(gun_vectors(gun_catalogue, *read))
            )
        self.policies, self.level0 = policies, level0
        # The teams a learned level 0 plays, in the order of the learners' rows (each team's by agent index).
        teams = (team,) if isinstance(team, int) else tuple(team)
        self.learned_teams: tuple[int, ...] = teams if level0 is not None else ()
        self.carry, self.latency, self.knobs, self.rays = carry, latency, tuple(knobs), rays
        self._field: HullField | None = None
        self._walls: _Walls | None = None
        self.field = field
        self.switches, self.slides = switches or Level0Switches(), slides
        # Whether every bot can jump, and whether the learners' jumps are ordered as the scripted bots' are: the
        # scripted level 0 presses no key by its own choice, a learned one does.
        self.jumping, self.jump_orders = jumps, jump_orders
        self.ray_step, self.ray_crouch, self.ray_refresh = ray_step, ray_crouch, ray_refresh
        if rays % ray_refresh:
            raise ValueError(f"a ring of {rays} rays does not divide into {ray_refresh} parts")
        self.scripted_teams = tuple(sorted(set(scripted_teams) - set(self.learned_teams)))

    def _weights(self, players: int) -> list[float]:
        """The weight each bot carries, as in level 0's own environment. The catalogue starts with the weapon of each
        agent. A drawn kit brings its own weight (`_of_kit`)."""
        kit = kit_values.load()
        named = [self.gun_catalogue[int(i)] for i in self._players[: self._learners]] if self.gun_catalogue else []
        carried = [w if isinstance(w, str) else w.weapon for w in named]
        carried += [DEFAULT_WEAPON] * (players - len(carried))
        return [kit_values.carried_weight(kit, w) for w in carried]

    def _own_armour(self, core: State) -> Any:
        """The one-hot of the armour class each learner wears in this life (`armour_class_of`), read off the factors
        that scale the rounds it takes: those of its drawn kit, else of its class. The first class (none) where no
        bot wears armour. None when level 0 does not read it."""
        if not self.switches.own_armour:
            return None
        worn = core.get("kit_armour", core.get("worn_armour"))
        if worn is None:
            return jnp.zeros((self._learners, OWN_ARMOUR_FEATURES), jnp.float32).at[:, 0].set(1.0)
        return armour_class_of(worn[self._players[: self._learners]])

    def _own_weight(self, core: State) -> Any:
        """The weight each learner carries over the heaviest: that of its drawn kit in this life, else of the kit of its
        own gun. None when level 0 does not read it."""
        if self.gun_weights is None:
            return None
        learners = self._players[: self._learners]
        held = core["kit_weight"] / weightmotion.MAX_WEIGHT if "kit_weight" in core else self.gun_weights
        return held[learners][:, None]

    def _learner_agents(self, batch: JaxBatch) -> np.ndarray[Any, Any]:
        """The agents a learned level 0 plays, one team after the other, and each team's rows (`team_rows`)."""
        agents = [np.flatnonzero(batch.team == team) for team in self.learned_teams]
        ends = np.cumsum([0, *(len(team) for team in agents)])
        self.team_rows = {t: slice(int(a), int(b)) for t, a, b in zip(self.learned_teams, ends, ends[1:], strict=False)}
        return np.concatenate([np.zeros(0, np.int64), *agents])

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0915
        own = self.policies.setup(batch)
        learners = self._learner_agents(batch)
        scripted = np.flatnonzero(np.isin(batch.team, self.scripted_teams))
        players = np.concatenate([learners, scripted])
        # The learners come first: `_learners` of them, then the scripted bots.
        self._players = jnp.asarray(players, jnp.int32)
        self._learners = len(learners)
        self._teams = jnp.asarray(np.asarray(batch.team)[players], jnp.int32)
        # How many times as fast each learner takes its launcher out (`mapgen.sim.guns.BOT_DRAW_RATE`).
        bots = bot_team(batch.team, batch.sim_map.attacking_team)[learners]
        self._learner_deploy = jnp.asarray(np.where(bots, BOT_DRAW_RATE, 1.0), jnp.float32)
        rounds = batch.alive.shape[0]
        # The bots stand where the batch placed them; from now on the motor moves them.
        batch.state["positions"] = batch.start_positions()
        driven = np.zeros(batch.alive.shape, bool)
        driven[:, players] = True
        batch.state["motor_driven"] = driven
        batch.state["fire_hold"] = np.zeros(batch.alive.shape, bool)
        # The bots that pull the trigger themselves: a learner's gun fires when its level 0 says so, whatever the bot
        # sees. A scripted bot fires at an enemy it has seen for its reaction time, or at a place it was told.
        # The entry is there in every world: the ticks are a compiled loop, which adds no entry.
        triggers = np.zeros(batch.alive.shape, bool)
        triggers[:, learners] = True
        batch.state["own_trigger"] = triggers
        # The aim error (yaw and pitch, degrees) of a bot that turns its own view: it is on its bullets, not on its
        # view.
        batch.state["shot_error"] = np.zeros((*batch.alive.shape, 2), np.float32)
        # A throw cancels the reload under way (`mapgen.sim.jaxguns.gun_tick`).
        batch.state["reload_cancel"] = np.zeros(batch.alive.shape, bool)
        if self.recoil_tables is not None and bool(np.any(np.asarray(self.recoil_tables.has_bipod))):
            # Whose bipod is down, and whose changes in this tick: the gun reads both.
            batch.state.update({name: np.zeros(batch.alive.shape, bool) for name in ("bipod_down", "bipod_changed")})
            # The seconds until the bipod is at rest: a reload asked before that waits.
            batch.state["bipod_left"] = np.zeros(batch.alive.shape, np.float32)
        # The order's fire mode, which the engagement's gun reads (`mapgen.sim.jaxguns.gun_tick`).
        batch.state.update({name: np.zeros(batch.alive.shape, bool) for name in ("fire_burst", "fire_semi")})
        if self.sights:
            # Who holds the aim button, as the engagement's gun reads it: a press ends a round-by-round load.
            batch.state["aim_held"] = np.zeros(batch.alive.shape, bool)
        batch.state["view"] = np.full((*batch.alive.shape, 2), np.nan, np.float32)
        # Where a bot turns that sees no enemy (`JaxBatch._turns`).
        batch.state["turn_point"] = np.zeros((*batch.alive.shape, 3), np.float32)
        batch.state["turn_from"] = np.zeros((*batch.alive.shape, 3), np.float32)
        batch.state["turn_steps"] = np.zeros(batch.alive.shape, bool)
        batch.state.update({name: np.full(batch.alive.shape, -1, np.int32) for name in ("turn_until", "turn_enemy")})
        # The pitch this tick's bullets and blasts set each agent's view punch to (`mapgen.sim.viewpunch`; NaN: none),
        # which the engagement and the explosives write and the learners' next step takes.
        batch.state.update({k: np.full(batch.alive.shape, np.nan, np.float32) for k in ("bullet_punch", "blast_punch")})
        # The way each bot's body faces (degrees), which picks the shape a bullet meets; NaN for a bot no motor drives.
        batch.state["body_yaw"] = np.full(batch.alive.shape, np.nan, np.float32)
        # The stance level 0 carries out, which the bullets read for the learners, and what a bullet hit left of each
        # bot's top speed (`mapgen.sim.speedfactors`), which the engagement sets.
        batch.state.update(
            {name: np.zeros(batch.alive.shape, bool) for name in ("crouched", "prone")},
            slowed=np.ones(batch.alive.shape, np.float32),
        )
        knobs = [self.knobs[i] if i < len(self.knobs) else DEFAULT_KNOBS for i in players]
        positions = np.asarray(batch.state["positions"])[:, players]
        self._stock_mates = self._mates_of_stock_bots(batch, players)
        switches = self.switches
        # A bot carries a bipod state when a learner's own weapon has a bipod.
        bipods = self.recoil_tables is not None and bool(np.any(np.asarray(self.recoil_tables.has_bipod)))
        # One round's motors are built bot by bot; every other round has the same ones at its own places.
        one_round = _with_weight(
            self._weights(len(players)),
            _with_crouch(
                _with_lean(
                    _with_weapon_lowering(
                        jax.tree.map(
                            lambda *xs: jnp.stack(xs),
                            *(motor_state(positions[0, i], knobs=k) for i, k in enumerate(knobs)),
                        ),
                        switches.weapon_lowering,
                    ),
                    switches.lean,
                ),
                switches.crouch,
            ),
        )
        one_round = _with_sights(_with_bipod(one_round, bipods), self.sights)
        if self._gun_aim:
            one_round = one_round._replace(gun=gunaim.initial(one_round.yaw.shape))
        if self.jumping:
            one_round = with_jump(one_round)
        batch.state.update(self._sights_state(batch.alive.shape))
        # What others hear of the motor (`mapgen.sim.soundevents`): how far each leans, and when its slide began.
        batch.state["slid_at"] = np.full(batch.alive.shape, -1.0, np.float32)
        # Whether its gun is down before a wall, or in a sprint or a slide.
        batch.state["gun_walled"] = np.zeros(batch.alive.shape, bool)
        batch.state["gun_sprint"] = np.zeros(batch.alive.shape, bool)
        # Whether it holds its breath.
        batch.state["breath"] = np.zeros(batch.alive.shape, bool)
        if self.switches.lean:
            batch.state["lean"] = np.zeros(batch.alive.shape, np.float32)
        placed_at = jnp.asarray(positions, jnp.float32)
        motors = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (rounds, *leaf.shape)), one_round)
        motors = motors._replace(position=placed_at, origin=placed_at, slide_origin=placed_at)
        # Where each agent's rounds start: its position, or a learner's leaned shot start.
        batch.state["shot_from"] = np.asarray(batch.state["positions"]).copy()
        # Where each agent's eye is from where it stands, which the batch's sight looks from (`mapgen.sim.sight`):
        # a bot the motor drives looks from its head, leaned and at its stance's height; any other from a standing
        # eye.
        batch.state["eye_offset"] = np.broadcast_to(
            np.array([0.0, 0.0, STAND_EYE_HEIGHT], np.float32), np.shape(batch.state["positions"])
        ).copy()
        one_queue = order_queue(_idle_order(pickups=self.pickups, sights=self.sights), math.ceil(self.latency))
        if self.jumping:
            # Who is in the air: nobody makes a step there.
            batch.state["airborne"] = np.zeros(batch.alive.shape, bool)
        self._ladders, self._ladder_aims = _ladder_tables(batch)
        self._jumps = _jump_tables(batch) if self.jumping else None
        # On the device, so it is an input of the tick like the ladder tables.
        self._water = jnp.asarray(water.batch_table(batch.sim_map.water))
        # What a respawned bot starts from again: a fresh motor (at its new place), carry and order queue.
        # On the device, so they are inputs of the tick and not constants of its trace.
        learned = self._learners
        self._fresh = jax.tree.map(
            jnp.asarray, (one_round, _stack(self.carry, 1, learned), _stack(one_queue, 1, learned))
        )
        self._fresh_script = jax.tree.map(jnp.asarray, _stack(self._script_queue(), 1, len(players) - learned))
        orders, search = self._pickup_state(rounds, learned, len(players))
        tree = {
            "motor": motors,
            "carry": _stack(self.carry, rounds, learned),
            "queue": _stack(one_queue, rounds, learned),
            # The scripted bots' intents on their way: they wait the learners' order latency too.
            "script_queue": _stack(self._script_queue(), rounds, len(players) - learned),
            "early": waits_less(batch.keys, len(players), self.latency),
            "velocity": np.zeros((rounds, len(players), 3), np.float32),
            # The scripted bots' stuck guards (`mapgen.sim.stuckguard`).
            "guard": jax.tree.map(np.asarray, guard_state(rounds, len(players) - learned)),
            # The ladder each bot is on (an index into the ladder tables' slots, -1 for none) and its steps on it.
            "climb_link": np.full((rounds, len(players)), -1, np.int32),
            "climb_time": np.zeros((rounds, len(players)), np.int32),
            # The downward speed of each bot in the air (units a second, 0 on the ground): level 0's fall.
            "fall_speed": np.zeros((rounds, len(players)), np.float32),
            "view_punch": np.zeros((rounds, learned, 2), np.float32),
            # Each learner's sightings of the target its order names (`level0io.see`), and which agent that is.
            "sighted": np.full((rounds, learned), -1, np.int32),
            "seen_times": np.full((rounds, learned, SIGHTINGS), np.nan, np.float32),
            "seen_points": np.zeros((rounds, learned, SIGHTINGS, 3), np.float32),
            **search,
            **self._drawn_state((rounds, len(players))),
            # The area each learner's last order named (-1: none), and whether the bot stood in it when that began.
            "ordered_to": np.full((rounds, learned), -1, np.int32),
            "stays": np.zeros((rounds, learned), np.bool_),
            **self._launcher_state(batch, rounds, learned),
            # Each learner's ray ring by world direction, and the decisions since its life began (`own_rays`).
            "rays": np.zeros((rounds, learned, self.rays, 3), np.float32),
            "ray_age": np.zeros((rounds, learned), np.int32),
        }
        if self._walls is not None and self._walls.gates is not None:
            # The time from which each door stands open (`mapgen.sim.doors.walk_through`).
            tree["doors"] = np.full((rounds, len(self._walls.gates.opens)), -np.inf, np.float32)
        if self.recoil_tables is not None:
            tree["recoil"] = jax.tree.map(np.asarray, _stack(_one_recoil(), rounds, learned))
            # The key data of the kicks of the rounds that leave in a tick: the view takes them in the next one.
            tree["recoil_key"] = np.zeros((rounds, learned, 2), np.uint32)
        leaves, self._tree = jax.tree_util.tree_flatten(tree)
        self._names = [f"level0.{k}" for k in range(len(leaves))]
        own.update({f"level0.{k}": np.asarray(leaf) for k, leaf in enumerate(leaves)} | orders)
        return own

    def _first_view(self, batch: JaxBatch, positions: Any, alive: Any, spawn_yaw: Any) -> Any:
        """P: the yaw (degrees) each bot starts a life with: the one that its spawn point faces. Where that is not known
        (a training region, a map cut for a test), a scripted bot looks to the side of its living enemies. A learner
        gets no such hint: it looks along x."""
        enemies = batch._enemies[self._players] & alive
        count = enemies.sum(axis=-1)
        middle = (enemies[..., None] * positions[None]).sum(axis=1) / jnp.maximum(count, 1)[:, None]
        yaw = jnp.degrees(positions_to(jnp, positions[self._players], middle))
        yaw = jnp.where((jnp.arange(count.shape[0]) >= self._learners) & (count > 0), yaw, 0.0)
        return jnp.where(jnp.isfinite(spawn_yaw), spawn_yaw, yaw).astype(jnp.float32)

    def _pickup_state(self, rounds: int, learned: int, bots: int) -> tuple[State, dict[str, Any]]:
        """The leaves of level 1's pickup orders (set by the host, only read here), and the state of the scripted bots'
        search. The learners have the orders, and with none (level 2) the scripted bots."""
        if not self.pickups:
            return {}, {}
        ordered = learned or bots
        orders = {
            PICKUP_HAS: np.zeros((rounds, ordered), bool),
            PICKUP_POINT: np.zeros((rounds, ordered, 3), np.float32),
            PICKUP_KIND: np.full((rounds, ordered), -1, np.int32),
        }
        search = _Search(
            np.full((rounds, ordered), PICKUP_NONE, np.int32),
            np.zeros((rounds, ordered, 3), np.float32),
            np.full((rounds, ordered), -1.0, np.float32),
        )
        return orders, {} if learned else {"search": search}

    def _launcher_state(self, batch: JaxBatch, rounds: int, learners: int) -> dict[str, Any]:
        """The learners' launchers at the start (none in play: nothing), and in the batch's state the line of each
        agent's launcher round where the agent aims it itself (else not finite)."""
        if self.launcher is None:
            return {}
        batch.state["launch_direction"] = np.full(np.shape(batch.state["positions"]), np.nan, np.float32)
        return {"hands": level0launcher.fresh((rounds, learners))}

    def _script_queue(self) -> Any:
        """One scripted bot's queue of intents on their way before the first step: idle ones."""
        idle = idle_intents(1)._replace(aim_error=jnp.zeros((1, 3), jnp.float32), prone=jnp.zeros(1, jnp.bool_))
        idle = idle._replace(turn_rate=jnp.zeros(1, jnp.float32), aim_path=jnp.zeros((1, HEAD_TICKS, 2), jnp.float32))
        idle = idle._replace(hip=jnp.zeros(1, jnp.bool_))
        return order_queue(jax.tree.map(lambda leaf: leaf[0], idle), math.ceil(self.latency))

    def learners_held(self, own: State, team: int) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
        """What the hook's state `own` holds of the bodies and level 0 of the learners, for a compiled function: their
        `motor`, the `carry` under the order rules and the `velocity` of the last step, as they are held (every agent),
        and the rows of `team`'s learners in them."""
        # The learners come first among the players, so their rows are the same in all three.
        held = jax.tree.map(lambda name: as_held(own, name), self._learner_tree())
        return held, np.arange(held["velocity"].shape[1])[self.team_rows[team]]

    def bipod_stance(self, own: State, team: int) -> np.ndarray[Any, Any] | None:
        """R x L: the motor's `bipod_stance` of `team`'s learners, on the host; None without bipods."""
        name = self._learner_tree()["motor"].bipod_stance
        return None if name is None else peek(own, name)[:, self.team_rows[team]]

    def _learner_tree(self) -> dict[str, Any]:
        """The names in the hook's state of what `learners_held` gives, in its structure."""
        names = jax.tree_util.tree_unflatten(self._tree, self._names)
        return {k: names[k] for k in ("motor", "velocity", "carry")}

    def read_names(self, team: int) -> list[str]:
        """The entries of the hook's state that the host reads of `team`'s learners after each tick."""
        if self.team_rows.get(team) is None:
            return []
        name = self._learner_tree()["motor"].bipod_stance
        return [] if name is None else [name]

    def pickup_status(self, own: State) -> Any:
        """R x L `pickup_status` (`mapgen.sim.level0order` PICKUP_*) that level 0 keeps in its carry, in the hook's
        state `own`; only for a hook with a carry under the order rules. With no learner, of every scripted bot."""
        names = jax.tree_util.tree_unflatten(self._tree, self._names)
        return as_held(own, names["search" if "search" in names else "carry"].pickup_status)

    @property
    def field(self) -> HullField | None:
        """The hull field of the map; the tick reads its arrays in `_walls`."""
        return self._field

    @field.setter
    def field(self, field: HullField | None) -> None:
        self._field = field
        self._walls = None if field is None else _walls_of(field)

    def inner_owners(self) -> tuple[object, ...]:
        """The policies this hook plays through, whose device arrays are inputs of its tick too."""
        return (self.policies,)

    def trace_key(self) -> Hashable:
        """What the tick reads as Python values. The level 0's params are constants of the trace: only a level 0 with
        the same params (`frozen_level0`) shares a program. The hull field's grids are inputs (`_walls`)."""
        return (
            self.policies.trace_key(),
            self.learned_teams,
            self.scripted_teams,
            self.level0,
            self.field is None,
            self.latency,
            self.rays,
            self.switches,
            self._gun_aim,
            self.slides,
            self.jumping,
            self.jump_orders,
            self.ray_step,
            self.ray_crouch,
            self.ray_refresh,
            self._tree,
            tuple(self._names),
            self.pickups,
            self.recoil_tables is not None,
            self.sights,
            None if self.launcher is None else self._launcher_row,
        )

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:  # noqa: PLR0912, PLR0915 - one tick of the bots: each step of their motor and world
        names = self._names
        mine = jax.tree_util.tree_unflatten(self._tree, [own[n] for n in names])
        rest = {k: v for k, v in own.items() if k not in names and k not in PICKUP_LEAVES}
        core, rest = self.policies.tick(batch, core, rest, sight=sight, key=key, tick=tick)
        p, count = self._players, self._learners
        learners = p[:count]
        positions = core["positions"]
        facing = self._first_view(batch, positions, core["alive"], core["spawn_yaw"][p])
        mine = self._renew(mine, core["respawned"][p], positions[p], facing)
        # The first tick of the round: no motor has set a view yet.
        starts = ~jnp.isfinite(core["view"][p, 0])
        mine["motor"] = mine["motor"]._replace(yaw=jnp.where(starts, facing, mine["motor"].yaw))
        present = core["alive"] & ~core["round_over"]
        ahead = core["kick_ahead"]
        if "recoil" in mine:
            mine, ahead = self._recoil(core, mine, present[p], key)
        motors: MotorState = _of_kit(core, p, mine["motor"], starts | core["respawned"][p])
        motors = motors._replace(position=positions[p])
        gone = batch.broken(core)
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        centers = batch._centers
        ids = whole(self.policies._ids, -1)
        intents, carry, queue, move_to = (
            self._route_intents(batch, core, rest, sight, tick),
            mine["carry"],
            mine["queue"],
            None,
        )
        rings = mine["rays"]
        sightings = (mine["sighted"], mine["seen_times"], mine["seen_points"])
        ordered = (mine["ordered_to"], mine["stays"])
        script_queue, hands, launches = mine["script_queue"], mine.get("hands"), None
        if jax.tree.leaves(script_queue):
            asked = intents
            intents, script_queue = jax.vmap(delayed_order)(script_queue, asked, mine["early"][count:])
            # The delay is one of our own runtime. A bot of the game turns, looks and fires in the update that decides
            # it.
            waits = ~jnp.isin(self._teams[count:], jnp.asarray(self.policies._stock_teams, jnp.int32))
            intents = jax.tree.map(
                lambda late, new: jnp.where(waits.reshape(-1, *(1,) * (new.ndim - 1)), late, new), intents, asked
            )
        if count:
            orders, ordered = self._with_move_points(batch, self._orders(rest, own), positions[learners], ordered)
            orders, queue = jax.vmap(delayed_order)(mine["queue"], orders, mine["early"][:count])
            hands, orders, launches = self._hands(core, hands, orders, present[learners], now)
            orders = self._with_charges(batch, core, orders)
            mine_motors = jax.tree.map(lambda leaf: leaf[:count], motors)
            ammo = core["ammo_estimate"][learners] if "ammo_estimate" in core else jnp.zeros(count, jnp.float32)
            measured = core["draw_seconds"][learners] if "draw_seconds" in core else jnp.zeros(count, jnp.float32)
            thrown = (ids[None, :] == orders.throw_area[:, None]) & (orders.throw_area[:, None] >= 0)
            throw_point = jnp.where(
                thrown.any(axis=-1)[:, None], centers[jnp.argmax(thrown, axis=-1)], positions[learners]
            )
            # A hit, a blast, a landing and the aim punch of its own rounds throw the view the bot sees off, not the
            # line of its bullets.
            punch = mine["view_punch"]
            lift = level0recoil.screen_punch(mine["recoil"]) if "recoil" in mine else 0.0
            seen_yaw, seen_pitch = clamp_view(mine_motors.yaw + punch[:, 0], mine_motors.pitch + punch[:, 1] + lift)
            rings = own_rays(
                self._walls,
                rings,
                mine["ray_age"],
                positions[learners],
                refresh=self.ray_refresh,
                step=self.ray_step,
                crouch=self.ray_crouch,
            )
            inputs = learner_input(
                mine_motors,
                mine["velocity"][:count],
                jax.vmap(lambda ring, yaw: ray_ring.turned(ring, yaw, axis=0))(rings, mine_motors.yaw),
                now,
                ammo_estimate=ammo,
                reloading=core["reloading"][learners],
                round_by_round=core["round_by_round"][learners],
                throw_point=throw_point,
                draw_seconds=measured,
                picked_kind=core["picked_kind"][learners] if "picked_kind" in core else None,
                own_weapon=None if self.gun_vectors is None else self.gun_vectors[self._guns_in_hand(core)],
                own_armour=self._own_armour(core),
                own_weight=self._own_weight(core),
                fire_mode=core["mode_seen"][learners] if "mode_seen" in core else None,
                habit=self._habits_of(core, learners),
            )
            inputs = inputs._replace(
                view=jnp.stack([seen_yaw, seen_pitch], axis=-1),
                server=server_input(batch.play_values, jnp.shape(seen_yaw)),
            )
            inputs = self._launcher_inputs(inputs, hands, now, core)
            inputs = self._route_inputs(inputs, batch, positions[learners], orders)
            inputs, sightings = self._sightings(inputs, sightings, core, sight, orders.aim_at, mine_motors.tracking_lag)
            assert self.level0 is not None
            learned, carry = jax.vmap(self.level0)(mine["carry"], inputs, orders)
            learned = self._taught(learned)
            move_to = orders.move_to
            intents = _joined(learned, self._taught(intents))
            if orders.plant is not None and orders.take_back is not None and intents.aim_error is not None:
                errors = _steady_aim(orders, intents.aim_error[:count])
                intents = intents._replace(aim_error=intents.aim_error.at[:count].set(errors))
        else:
            intents = self._taught(intents)
        intents = self._sights_asked(intents)
        core, searched, intents = self._scripted_pickups(core, mine, own, intents, now)
        # The area each bot's route goes to: the learner's order's, the scripted bot's next area.
        scripted_to = intents.move_to[count:]
        move_to = scripted_to if move_to is None else jnp.concatenate([move_to, scripted_to])
        match = (ids[None, :] == intents.move_to[:, None]) & (intents.move_to[:, None] >= 0)
        where = jnp.argmax(match, axis=-1)
        has_walk = match.any(axis=-1)
        walk_to = centers[where]
        intents = self._jump_orders(batch, positions[p], intents, motors)
        guard, intents = self._unstuck(mine, intents, positions[p], walk_to, has_walk, tick)
        if self.jumping and "hands_free_at" in core:
            intents = intents._replace(jump=intents.jump & self._no_throw_runs(core, hands, now))
        intents, walk_to = self._kept_apart(intents, positions, walk_to, has_walk, present, mine["climb_link"] >= 0)
        keys = jax.random.split(jax.random.fold_in(key, MOTOR_STREAM), p.shape[0])
        wall = self._wall_ahead(motors, core["gun_length"][p], batch.breaking, core)
        intents = standing_on_ladder(self._bipod_in_hand(core, intents, hands, now), mine["climb_link"] >= 0)
        surface, over = self._bipod_surface(core, motors, intents)
        motors, drawn, sights_ready = self._sights_ready(core, mine, motors, now)
        intents = held_by_bipod(intents, motors.bipod_stance, surface)
        has_walk = has_walk & (intents.move_to >= 0)
        climbs = mine["climb_link"] >= 0
        slowed = jnp.where(core["respawned"][p], 1.0, core["slowed"][p])
        slows = {
            "reloading": self._reloads(core, hands),
            "slowed": slowed,
            "grounded": climbs | (mine["fall_speed"] == 0.0),
        }
        step = jax.vmap(
            lambda m, i, w, h, k, a, c, s, e, f, b, n, d, t, r, q, slow: motor_step(
                m,
                i,
                now,
                TICK,
                positions,
                present,
                w,
                h,
                k,
                a,
                climbing=c,
                bipod_surface=s,
                bipod_eye=e,
                body_fits=f,
                bipod_seconds=b,
                lean_blocked=n,
                water=d,
                sights_seconds=t,
                sights_ready=r,
                gun_queued=q,
                values=batch.play_values,
                **slow,
            )
        )
        bots = (
            motors,
            intents,
            walk_to,
            has_walk,
            keys,
            wall,
            climbs,
            surface,
            over,
            self._body_fits(batch, motors, gone),
            self._bipod_seconds(core),
            self._lean_blocked(motors, intents),
            water.depth(jnp, self._water, positions[p]),
            core["sights_seconds"][p] if self.sights else None,
            sights_ready,
            core["gun_queue"][p] > 0 if "gun_queue" in core else jnp.zeros(p.shape[0], jnp.bool_),
            slows,
        )
        # The guns of the learners, which turn their own views, point beside them.
        aims = self._aims_in_hand(core, hands, slows)
        if count == p.shape[0]:
            moved = step(*bots[:-1], aims)
        elif intents.view_change is None:
            moved = step(*bots)
        else:
            # The learners turn their own views; the motor turns the scripted bots' views to their targets.
            first, second = (
                jax.tree.map(lambda leaf, at=at: leaf[at], bots) for at in (slice(count), slice(count, None))
            )
            scripted = (second[0], second[1]._replace(view_change=None), *second[2:])
            moved = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), step(*first[:-1], aims), step(*scripted))
        live = present[p]
        target = jnp.where(live[:, None], moved.position, positions[p])
        crouched = _crouched(moved, intents)
        body = jax.vmap(body_stance)(moved, intents.crouch)
        toward = jnp.where(has_walk, where, -1)
        falls = live & (mine["climb_link"] < 0)
        doors = mine.get("doors")
        if doors is not None:
            assert self._walls is not None
            target, doors = walk_through(self._walls.gates, doors, positions[p], target, live, now)
        # The bots that jump in this tick, and those in the air (after a jump or over a ledge).
        up, flies = jnp.zeros_like(falls), jnp.zeros_like(falls)
        if self.jumping:
            up = moved.airborne_jump & ~motors.airborne_jump
            flies = falls & (moved.airborne_jump | (mine["fall_speed"] != 0.0))
        new_position, floors = self._players_move(
            batch, positions[p], target, body, live, toward, mine["fall_speed"], falls, up, flies, gone
        )
        # Level 0's own ladder rules (`climb_on_ladders`): the bot mounts, climbs and leaves a ladder as there.
        climbed, climb_link, climb_time = self._climb(
            batch,
            new_position,
            intents,
            walk_to,
            has_walk,
            move_to,
            body > 0,
            jnp.where(self._views_owned(intents, present), moved.yaw, jnp.nan),
            live,
            mine["climb_link"],
            mine["climb_time"],
        )
        # A bot that walked off a ledge falls over time and pays for the landing, as in level 0's own environment.
        air = None
        if self.jumping:
            head = floors if self._walls is not None else jnp.full(floors.shape, -jnp.inf, jnp.float32)
            air = (flies, self._flight(batch, positions[p], climbed, body, mine["fall_speed"], up, head, gone))
        climbed, fall_speed, landed = self._fall(
            positions[p, 2], floors, climbed, mine, climb_link=climb_link, live=live, air=air
        )
        jumped = moved.airborne_jump
        if self.jumping:
            moved = jumping.flown(moved, fall_speed != 0.0, now + jnp.float32(TICK))
        # A bot that the walls or another bot held back keeps only the speed it made.
        walk = weightmotion.held_back(moved.walk, positions[p], target, climbed, TICK)
        moved = moved._replace(position=climbed, walk=walk)
        slid_at = moved.slide_since
        if self.slides:
            off = (fall_speed != 0.0) | (climb_link >= 0)
            moved, broke = self._slides_met(batch, core, moved, (positions[p], target, climbed), now, off, live)
            core = {**core, **broke}
        # A lowered weapon fires no round, as in level 0's own environment.
        lowered = walled = running = jnp.zeros(p.shape[0], jnp.bool_)
        if moved.weapon_ready_at is not None:
            walled, running = gun_down(moved, now)
            lowered = moved.weapon_ready_at > now + jnp.float32(TICK)
        if moved.bipod_ready_at is not None:
            lowered = lowered | (moved.bipod_ready_at > now + jnp.float32(TICK))
        held = ~intents.fire | lowered | (climb_link >= 0) | self._still_reacts(moved, intents, now, count)
        hold = jnp.zeros(core["alive"].shape, jnp.bool_).at[p].set(held)
        # A scripted bot that fires at a place has no enemy there: it pulls the trigger itself, once it points there.
        told = ~jnp.isnan(self._fire_places(rest, core["alive"].shape[0])[p, 0])
        at_place = live & told & intents.fire & self._points_there(moved, intents)
        shot, head = jax.vmap(leaned_points)(moved)
        head_from = positions.at[p].set(head)
        view = core["view"].at[p].set(jnp.stack([moved.yaw, moved.pitch], axis=-1))
        core = {
            **self._land(core, landed, live, batch.play_values),
            "positions": positions.at[p].set(climbed),
            "climbing": core["climbing"].at[p].set(climb_link >= 0),
            "on_ladder": core["on_ladder"].at[p].set(self._on_ladder(climb_link, climb_time)),
            "shot_from": positions.at[p].set(shot),
            "fire_hold": hold,
            "own_trigger": core["own_trigger"].at[p[count:]].set(at_place[count:]),
            "view": view,
            "kick_ahead": ahead,
            "body_yaw": core["body_yaw"].at[p].set(body_yaw(moved)),
            "shot_error": core["shot_error"].at[p].set(self._shot_error(moved, intents, count)),
            "crouched": core["crouched"].at[p].set(crouched & live),
            "prone": core["prone"].at[p].set((body == STANCES.index("prone")) & live),
            "gun_walled": core["gun_walled"].at[p].set(walled & live),
            "gun_sprint": core["gun_sprint"].at[p].set(running & live),
            "slid_at": core["slid_at"].at[p].set(jnp.where(live, jnp.nan_to_num(slid_at, nan=-1.0), -1.0)),
            **({"lean": core["lean"].at[p].set(jnp.where(live, moved.lean, 0.0))} if self.switches.lean else {}),
            **({"airborne": core["airborne"].at[p].set(fall_speed != 0.0)} if self.jumping else {}),
            "eye_offset": self._eye_offset(positions.at[p].set(climbed), head_from, moved),
            "slowed": core["slowed"]
            .at[p]
            .set(speedfactors.recovered(slowed, live & (climb_link < 0) & (fall_speed == 0.0), TICK)),
        }
        if "bipod_down" in core and moved.bipod_stance is not None:
            down = core["bipod_down"].at[p].set((moved.bipod_stance >= 0) & live)
            core |= {"bipod_down": down, "bipod_changed": down != core["bipod_down"]}
            still = jnp.where(live, moved.bipod_ready_at - (now + jnp.float32(TICK)), 0.0)
            core["bipod_left"] = core["bipod_left"].at[p].set(jnp.maximum(still, 0.0))
        core |= {"sights": core["sights"].at[p].set(jnp.where(live, moved.sights, 0.0))} if self.sights else {}
        if self._gun_aim:
            core |= {"breath": core["breath"].at[p].set(moved.gun.held & live)}
        if "recoil" in mine:
            punch = jnp.where(live[:count], level0recoil.screen_punch(mine["recoil"]), 0.0)
            core |= {"screen_punch": core["screen_punch"].at[learners].set(punch)}
        if count:
            learned_part = jax.tree.map(lambda leaf: leaf[:count], intents)
            core, rest = self._requests(core, rest, learned_part, live[:count], tick)
            pressed = live[:count] & learned_part.fire & ~lowered[:count] & (climb_link[:count] < 0)
            core = self._launch(
                core, hands, launches, pressed, now, None if moved.gun is None else moved.gun.off[:count]
            )
        velocity = jnp.where(live[:, None], (climbed - positions[p]) / TICK, 0.0)
        tree = {
            "motor": moved,
            "carry": carry,
            "queue": queue,
            "script_queue": script_queue,
            "early": mine["early"],
            "velocity": velocity,
            "guard": guard,
            "climb_link": climb_link,
            "climb_time": climb_time,
            "fall_speed": fall_speed,
            "view_punch": self._punched(core, mine, landed[:count], live[:count], key, jumped, up, batch.play_values),
            "sighted": sightings[0],
            "seen_times": sightings[1],
            "seen_points": sightings[2],
            **searched,
            "ordered_to": ordered[0],
            "stays": ordered[1],
            **drawn,
            "rays": rings,
            "ray_age": mine["ray_age"] + 1,
        }
        if "recoil" in mine:
            tree["recoil"] = mine["recoil"]
            core, tree["recoil_key"] = self._kicks(core, moved, velocity, key)
        tree |= {} if hands is None else {"hands": hands}
        if doors is not None:
            tree["doors"] = doors
        leaves = jax.tree_util.tree_leaves(tree)
        out = {**rest, **dict(zip(names, leaves, strict=True))}
        return core, {**out, **{k: own[k] for k in PICKUP_LEAVES if k in own}}

    def _guns_in_hand(self, core: State) -> Any:
        """The catalogue row of the gun in each learner's hand; before an engagement publishes one, its own gun."""
        learners = self._players[: self._learners]
        return core["gun_row"][learners] if "gun_row" in core else learners

    def _recoil_in_hand(self, core: State) -> level0recoil.RecoilTable:
        rows = self._guns_in_hand(core)
        return jax.tree.map(lambda leaf: leaf[rows], self.recoil_tables)

    def _aims_in_hand(self, core: State, hands: Any, slows: dict[str, Any]) -> dict[str, Any]:
        """The learners' rows of `slows`, and with guns that point beside the view what turns them (`motor_step`): the
        table of the gun, or launcher, in each hand and the suppression of its bot."""
        count = self._learners
        mine = jax.tree.map(lambda leaf: leaf[:count], slows)
        if not self._gun_aim:
            return mine
        table = self._recoil_in_hand(core).aim
        if hands is not None and self._launcher_aim is not None:
            held = self._launcher_aim
            if "kit_launcher" in core:
                held = jax.tree.map(lambda rows: rows[hands.launcher], self._kit_launcher_aim)
            table = jax.tree.map(
                lambda own, gun: jnp.where(jnp.reshape(hands.out, (-1,) + (1,) * (gun.ndim - 1)), own, gun),
                held,
                table,
            )
        level = core["suppression"][self._players[:count]] if "suppression" in core else jnp.zeros(count, jnp.float32)
        return {**mine, "gun_table": table, "suppression": level}

    def _beside_view(self, motor: MotorState) -> tuple[Any, Any, Any]:
        """What `gunaim.kicked` and `gunaim.rounds` read of each learner: its gun, its sights and its bipod."""
        count, none = self._learners, jnp.zeros(self._learners, jnp.float32)
        return (
            jax.tree.map(lambda leaf: leaf[:count], motor.gun),
            none if motor.sights is None else motor.sights[:count],
            none > 0.0 if motor.bipod_stance is None else motor.bipod_stance[:count] >= 0,
        )

    def _recoil(self, core: State, mine: dict[str, Any], live: Any, key: Any) -> tuple[dict[str, Any], Any]:
        """The bots' state with the recoil of the rounds the engagement counted last tick, and the turn (A x 2: yaw
        and pitch) that the kick still gives the view before the next rounds leave. As in level 0's own environment,
        the kick turns the view before the learner reads it, and the stance and speed are those of the tick the rounds
        left in. A bot that is not alive fires nothing."""
        count, learners = self._learners, self._players[: self._learners]
        motor: MotorState = mine["motor"]
        back = core["respawned"][learners]
        tables = self._recoil_in_hand(core)
        shots = jnp.where(live[:count] & ~back, core["shots_fired"][learners], 0)
        recoil, kick = jax.vmap(
            lambda table, state, n, k, at, how: level0recoil.after_shots(table, state, n, k, TICK, first=at, **how)
        )(
            tables,
            mine["recoil"],
            shots,
            jax.random.wrap_key_data(mine["recoil_key"]),
            core["shot_offset"][learners],
            self._footing(core, motor, mine["velocity"]),
        )
        yaw, pitch = clamp_view(motor.yaw[:count] + kick[:, 0], motor.pitch[:count] + kick[:, 1])
        motor = motor._replace(yaw=motor.yaw.at[:count].set(yaw), pitch=motor.pitch.at[:count].set(pitch))
        if self._gun_aim:
            gun, up, down = self._beside_view(motor)
            gun = jax.vmap(gunaim.kicked)(tables.aim, gun, kick, up, down)
            motor = motor._replace(gun=jax.tree.map(lambda old, new: old.at[:count].set(new), motor.gun, gun))
        ahead = jax.vmap(level0recoil.kick_before_shot)(tables, recoil)
        return {**mine, "motor": motor, "recoil": recoil}, core["kick_ahead"].at[learners].set(ahead)

    def _footing(self, core: State, motor: MotorState, velocity: Any) -> dict[str, Any]:
        """How each learner stands and moves in the tick in which its rounds leave: what scales their kicks."""
        count, learners = self._learners, self._players[: self._learners]
        how = {
            "crouched": core["crouched"][learners],
            "prone": core["prone"][learners],
            "speed": jnp.linalg.norm(velocity[:count], axis=-1),
        }
        if motor.lean is not None:
            how["lean"] = motor.lean[:count]
        if motor.bipod_stance is not None:
            how["deployed"] = motor.bipod_stance[:count] >= 0
        if motor.sights is not None:
            how["aimed"] = motor.sights[:count]
        if motor.stamina is not None:
            how["spent"] = stamina_spent(motor)[:count]
        if motor.gun is not None:
            how["holds"] = motor.gun.held[:count]
        return how

    def _kicks(self, core: State, motor: MotorState, velocity: Any, key: Any) -> tuple[State, Any]:
        """The core with the turn of each round of this tick by the rounds before it, and the key data of those kicks:
        the bot cannot answer a kick before the next round leaves, as at level 0."""
        count = self._learners
        keys = jax.random.split(jax.random.fold_in(key, RECOIL_STREAM), count)
        kicks = jax.vmap(lambda table, k, how: level0recoil.kick_between(table, k, ROUNDS_PER_STEP, **how))(
            self._recoil_in_hand(core), keys, self._footing(core, motor, velocity)
        )
        if self._gun_aim:
            # The kicks turn the gun more than the view: the first round by what is left of the last one's.
            learners = self._players[:count]
            gun, up, down = self._beside_view(motor)
            turns = kicks + core["kick_ahead"][learners][:, None]
            beside = jax.vmap(gunaim.rounds)(self._recoil_in_hand(core).aim, gun, turns, up, down)
            core = {**core, "shot_error": core["shot_error"].at[learners].add(beside[:, 0] - gun.off)}
            kicks = kicks + beside - beside[:, :1]
        core = {**core, "kick_between": core["kick_between"].at[self._players[:count]].set(kicks)}
        return core, jax.random.key_data(keys)

    def _unstuck(  # noqa: PLR0917 - the pieces of one bot's step
        self, mine: dict[str, Any], intents: IntentArrays, positions: Any, walk_to: Any, has_walk: Any, tick: Any
    ) -> tuple[Any, IntentArrays]:
        """The scripted bots' stuck recovery (`mapgen.sim.stuckguard`), as the plugin's scripted level 0 has it: a bot
        whose wished move reads under the stuck speed for the stuck time walks half ahead and half aside for the
        recovery time, and with `jumping` on it jumps once as that starts. Learners get none. Returns the guards and the
        intents with the recovery's move point."""
        count = self._learners
        goal = jnp.where(intents.has_move_point[:, None], intents.move_point, walk_to)
        has_goal = intents.has_move_point | ((intents.move_to >= 0) & has_walk)
        ahead = (goal - positions)[count:, :2]
        wished = jnp.where(has_goal[count:] & (jnp.hypot(ahead[:, 0], ahead[:, 1]) > 1.0), 1.0, 0.0)
        speed = jnp.hypot(mine["velocity"][count:, 0], mine["velocity"][count:, 1])
        guard, hop, side = guard_step(mine["guard"], tick, wished, speed)
        length = jnp.maximum(jnp.hypot(ahead[:, 0], ahead[:, 1]), 1e-6)
        way = recovery_direction(ahead[:, 0] / length, ahead[:, 1] / length, side)
        point = positions[count:] + jnp.concatenate([way, jnp.zeros((way.shape[0], 1))], axis=-1) * RECOVERY_REACH
        recovering = side != 0
        scripted = intents.move_point[count:]
        script_has = intents.has_move_point[count:]
        if self.jumping:
            intents = intents._replace(jump=intents.jump.at[count:].set(intents.jump[count:] | hop))
        return guard, intents._replace(
            move_point=intents.move_point.at[count:].set(jnp.where(recovering[:, None], point, scripted)),
            has_move_point=intents.has_move_point.at[count:].set(script_has | recovering),
        )

    def _views_owned(self, intents: IntentArrays, present: Any) -> Any:
        """Which of the bots own their views (`view_owned`): a view change is the learners' alone."""
        aimed = jax.vmap(view_owned, in_axes=(0, None))(intents._replace(view_change=None), present)
        if intents.view_change is None:
            return aimed
        return aimed | (jnp.arange(aimed.shape[0]) < self._learners)

    def _climb(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        batch: JaxBatch,
        positions: Any,
        intents: IntentArrays,
        walk_to: Any,
        has_walk: Any,
        move_to: Any,
        crouched: Any,
        view: Any,
        live: Any,
        link: Any,
        time: Any,
    ) -> tuple[Any, Any, Any]:
        return _hook_climb(
            self, batch, positions, intents, walk_to, has_walk, move_to, crouched, view, live, link, time
        )

    def _on_ladder(self, link: Any, time: Any) -> Any:
        return _hook_on_ladder(self, link, time)

    def _jump_orders(self, batch: JaxBatch, positions: Any, intents: IntentArrays, motors: MotorState) -> IntentArrays:
        return _hook_jump_orders(self, batch, positions, intents, motors)

    def _route_intents(self, batch: JaxBatch, core: State, own: State, sight: Any, tick: Any) -> IntentArrays:
        return _hook_route_intents(self, batch, core, own, sight, tick)

    def _fire_places(self, own: State, agents: int) -> Any:
        return _hook_fire_places(self, own, agents)

    def _places_to_look(self, core: State, own: State, idles: IntentArrays, tick: Any) -> tuple[IntentArrays, Any, Any]:
        return _hook_places_to_look(self, core, own, idles, tick)

    @staticmethod
    def _charge_places(batch: JaxBatch, core: State, players: Any) -> ChargePlaces:
        return _hook_charge_places(batch, core, players)

    def _orders(self, policies: State, own: State) -> Order:
        return _hook_orders(self, policies, own)

    def _with_charges(self, batch: JaxBatch, core: State, orders: Order) -> Order:
        return _hook_with_charges(self, batch, core, orders)

    def _scripted_pickups(
        self, core: State, mine: dict[str, Any], own: State, intents: IntentArrays, now: Any
    ) -> tuple[State, dict[str, Any], IntentArrays]:
        return _hook_scripted_pickups(self, core, mine, own, intents, now)

    def _fall(
        self,
        before: Any,
        floor: Any,
        placed: Any,
        mine: dict[str, Any],
        *,
        climb_link: Any,
        live: Any,
        air: tuple[Any, jumping.Flight] | None = None,
    ) -> tuple[Any, Any, Any]:
        return _hook_fall(self, before, floor, placed, mine, climb_link=climb_link, live=live, air=air)

    def _flight(  # noqa: PLR0917
        self, batch: JaxBatch, start: Any, end: Any, stance: Any, speed: Any, up: Any, head: Any, gone: Any = None
    ) -> jumping.Flight:
        return _hook_flight(self, batch, start, end, stance, speed, up, head, gone)

    @staticmethod
    def _nav_over(batch: JaxBatch, xy: Any, z: Any) -> tuple[Any, Any]:
        return _hook_nav_over(batch, xy, z)

    def _nav_floor(self, batch: JaxBatch, xy: Any, z: Any) -> Any:
        return _hook_nav_floor(self, batch, xy, z)

    def _nav_wall(self, batch: JaxBatch, xy: Any, low: Any, z: Any) -> Any:
        return _hook_nav_wall(self, batch, xy, low, z)

    def _land(self, core: State, landed: Any, live: Any, values: PlayValues = GAME_VALUES) -> State:
        return _hook_land(self, core, landed, live, values)

    def _punched(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        core: State,
        mine: dict[str, Any],
        landed: Any,
        live: Any,
        key: Any,
        jumped: Any,
        up: Any,
        values: PlayValues = GAME_VALUES,
    ) -> Any:
        return _hook_punched(self, core, mine, landed, live, key, jumped, up, values)

    def _next_links(self, batch: JaxBatch, positions: Any, move_to: Any) -> Any:
        return _hook_next_links(self, batch, positions, move_to)

    def _with_move_points(
        self, batch: JaxBatch, orders: Order, positions: Any, kept: tuple[Any, Any]
    ) -> tuple[Order, tuple[Any, Any]]:
        return _hook_with_move_points(self, batch, orders, positions, kept)

    def _sightings(  # noqa: PLR0917 - the pieces of the learners' step
        self, inputs: Level0Input, kept: tuple[Any, Any, Any], core: State, sight: Any, aim_at: Any, lag: Any
    ) -> tuple[Level0Input, tuple[Any, Any, Any]]:
        return _hook_sightings(self, inputs, kept, core, sight, aim_at, lag)

    def _reloads(self, core: State, hands: Any) -> Any:
        return _hook_reloads(self, core, hands)

    def _hands(self, core: State, hands: Any, orders: Order, live: Any, now: Any) -> tuple[Any, Order, Any]:
        return _hook_hands(self, core, hands, orders, live, now)

    def _draw_included(self, core: State, hands: Any) -> Any:
        return _hook_draw_included(self, core, hands)

    def _launch(  # noqa: PLR0917 - what a shot of the launcher needs
        self, core: State, hands: Any, area: Any, pressed: Any, now: Any, beside: Any = None
    ) -> State:
        return _hook_launch(self, core, hands, area, pressed, now, beside)

    @staticmethod
    def _habits_of(core: State, learners: Any) -> dict[str, Any]:
        return _hook_habits_of(core, learners)

    def _launcher_inputs(self, inputs: Level0Input, hands: Any, now: Any, core: State) -> Level0Input:
        return _hook_launcher_inputs(self, inputs, hands, now, core)

    def _route_inputs(self, inputs: Level0Input, batch: JaxBatch, positions: Any, orders: Any) -> Level0Input:
        return _hook_route_inputs(self, inputs, batch, positions, orders)

    def _lookaheads(self, batch: JaxBatch, positions: Any, move_next: Any) -> Any:
        return _hook_lookaheads(self, batch, positions, move_next)

    def _players_move(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        batch: JaxBatch,
        start: Any,
        target: Any,
        stance: Any,
        live: Any,
        toward: Any,
        fall_speed: Any,
        falls: Any,
        up: Any,
        flies: Any,
        gone: Any = None,
    ) -> tuple[Any, Any]:
        return _hook_players_move(self, batch, start, target, stance, live, toward, fall_speed, falls, up, flies, gone)

    @staticmethod
    def _nav_way(batch: JaxBatch, start: Any, target: Any, toward: Any) -> tuple[Any, Any, Any]:
        return _hook_nav_way(batch, start, target, toward)

    def _hull_move(  # noqa: PLR0917
        self, batch: JaxBatch, start: Any, target: Any, stance: Any, toward: Any, gone: Any = None
    ) -> Any:
        return _hook_hull_move(self, batch, start, target, stance, toward, gone)

    @staticmethod
    def _slides_met(  # noqa: PLR0917
        batch: JaxBatch, core: State, moved: MotorState, way: tuple[Any, Any, Any], now: Any, off: Any, live: Any
    ) -> tuple[MotorState, State]:
        return _hook_slides_met(batch, core, moved, way, now, off, live)

    def _eye_offset(self, positions: Any, head_from: Any, moved: MotorState) -> Any:
        return _hook_eye_offset(self, positions, head_from, moved)

    @staticmethod
    def _shot_error(moved: MotorState, intents: IntentArrays, learners: int) -> Any:
        return _hook_shot_error(moved, intents, learners)

    def _mates_of_stock_bots(self, batch: JaxBatch, players: Any) -> Any:
        return _hook_mates_of_stock_bots(self, batch, players)

    def _kept_apart(  # noqa: PLR0917 - the walk of each player
        self, intents: IntentArrays, positions: Any, walk_to: Any, has_walk: Any, present: Any, climbs: Any
    ) -> tuple[IntentArrays, Any]:
        return _hook_kept_apart(self, intents, positions, walk_to, has_walk, present, climbs)

    @staticmethod
    def _still_reacts(moved: MotorState, intents: IntentArrays, now: Any, learners: int) -> Any:
        return _hook_still_reacts(moved, intents, now, learners)

    @staticmethod
    def _points_there(moved: MotorState, intents: IntentArrays) -> Any:
        return _hook_points_there(moved, intents)

    def _taught(self, intents: IntentArrays) -> IntentArrays:
        return _hook_taught(self, intents)

    def _no_throw_runs(self, core: State, hands: Any, now: Any) -> Any:
        return _hook_no_throw_runs(self, core, hands, now)

    def _bipod_in_hand(self, core: State, intents: IntentArrays, hands: Any, now: Any) -> IntentArrays:
        return _hook_bipod_in_hand(self, core, intents, hands, now)

    def _body_fits(self, batch: JaxBatch, motors: MotorState, gone: Any) -> Any:
        return _hook_body_fits(self, batch, motors, gone)

    def _sights_asked(self, intents: IntentArrays) -> IntentArrays:
        return _hook_sights_asked(self, intents)

    def _sights_state(self, shape: tuple[int, ...]) -> dict[str, Any]:
        return _hook_sights_state(self, shape)

    def _drawn_state(self, shape: tuple[int, int]) -> dict[str, Any]:
        return _hook_drawn_state(self, shape)

    def _sights_ready(
        self, core: State, mine: dict[str, Any], motors: MotorState, now: Any
    ) -> tuple[MotorState, dict[str, Any], Any]:
        return _hook_sights_ready(self, core, mine, motors, now)

    def _bipod_seconds(self, core: State) -> Any:
        return _hook_bipod_seconds(self, core)

    def _bipod_surface(self, core: State, motors: MotorState, intents: IntentArrays) -> Any:
        return _hook_bipod_surface(self, core, motors, intents)

    def _lean_blocked(self, motors: MotorState, intents: IntentArrays) -> Any:
        return _hook_lean_blocked(self, motors, intents)

    def _wall_ahead(self, motors: MotorState, length: Any, table: Any = None, core: State | None = None) -> Any:
        return _hook_wall_ahead(self, motors, length, table, core)

    @staticmethod
    def _renewed_hands(mine: dict[str, Any], back: Any) -> dict[str, Any]:
        return _hook_renewed_hands(mine, back)

    def _renew(self, mine: dict[str, Any], back: Any, positions: Any, facing: Any = 0.0) -> dict[str, Any]:
        return _hook_renew(self, mine, back, positions, facing)

    def _requests(self, core: State, own: State, intents: IntentArrays, live: Any, tick: Any) -> tuple[State, State]:
        return _hook_requests(self, core, own, intents, live, tick)


__all__ = [
    "LEARNED_ACTION",
    "SEARCH_RADIUS",
    "SEARCH_SECONDS",
    "Level0",
    "Level0Carry",
    "Level0Hook",
    "Level0Input",
    "Level0Switches",
    "delayed_order",
    "frozen_level0",
    "latency_steps",
    "learned_carry",
    "learned_intents",
    "learned_level0",
    "learner_input",
    "level0_carry",
    "level0_features",
    "order_queue",
    "own_rays",
    "pickup_progress",
    "scripted_level0",
    "under_order_rules",
    "waits_less",
]
