"""The stock-defender policy: what draws a bot where, and play inside the JAX core."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.build.bot_settings import BOT_SETTINGS
from mapgen.model.nav import HidingSpotFlag
from mapgen.sim import (
    bullet_hits,
    jaxmotor,
    jaxstock,
    kit_draw,
    ledger,
    level0recoil,
    live_classes,
    server_settings,
    sightfield,
    stepperception,
    weapon_stats,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.areageometry import jump_edges
from mapgen.sim.explosive_use import DANGERS, FLASH, FRAG, LAUNCHER, SMOKE, body_behind
from mapgen.sim.fireperception import BOT_ATTACK_MOVES, BOT_ATTACK_RANGES, BOT_SUPPRESSES
from mapgen.sim.jaxbatch import (
    TICK,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    JaxPolicies,
    agent_squared_distances,
    clear_loop_cache,
    loop_traces,
    walk_units,
)
from mapgen.sim.jaxstock import (
    CALM_PATH,
    CHASE_AFTER,
    COMBAT,
    DARK_CROUCH,
    DARK_PRONE,
    DARK_PRONE_OVER,
    FIT_PARAMETERS,
    FORGET,
    GUARD,
    GUARD_SECONDS,
    HOLD,
    HOLD_LEAVES,
    HOLD_SLOT,
    HUNT_FROM,
    HURRY_OVER,
    HURRY_PATH,
    IDLE,
    IDLE_SLOT,
    LEAVE_GUARD,
    LIGHT_LOW,
    LIGHT_MEDIUM,
    LOOK,
    LOW_OVER,
    PLUGIN_SETTINGS,
    POSTURE_AGAIN,
    POSTURES,
    PRONE_FROM,
    REACH,
    RETAKE,
    RUN_AGAIN,
    SILHOUETTE_CLOSE,
    SILHOUETTE_EVERY,
    STILL_SPEED,
    STOCK_CVARS,
    STOCK_SETTINGS,
    SettingsChoice,
    StockParams,
    StockSettings,
    StockState,
    _menace,
    aim_error,
    aim_offset,
    attack_stance,
    drawn_posture,
    first_shot_delay,
    fit_inputs,
    idle_draw,
    named_areas,
    reached_areas,
    server_clock,
    steady_seconds,
    stock_defenders,
    stock_params,
    stock_policies,
    stock_state,
    stock_tables,
)
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import STANCES, VIEW_AHEAD, StockFacts, TeamObservations
from mapgen.sim.settings import ROUND_SERVER, EngagementParams
from mapgen.sim.sightfield import walled_ahead
from mapgen.sim.weapon_stats import bot_recoil
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, wide_corridor_map
from tests.sim.support import with_rays_like_nav

# Area id -> the x of its centre. Areas 1 to 6 form a corridor; area 7 is near the first objective but has
# no edge, so no spawn reaches it. Area 5 is exactly `REACH` from the first objective, area 6 one more.
CENTRES = {1: 0.0, 2: 1000.0, 3: 2000.0, 4: 3000.0, 5: REACH, 6: REACH + 1, 7: 500.0}
DEFENDERS = (1, 2, 3)
# What the server library does, read from its code.
READS: dict[str, Any] = {
    r["name"].removeprefix("stock_bot."): r["expected"]
    for r in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["static_reads"]
    if r["name"].startswith("stock_bot.")
}
ATTACKER = 0
SHARPSHOOTER = live_classes.names(live_classes.load()).index(jaxstock.HOLDER)
HIDDEN, EXPOSED = 0, int(HidingSpotFlag.EXPOSED)


def _area(i: int, spots: tuple[int, ...] = ()) -> SimArea:
    x = CENTRES[i]
    corners = ((x - 40, -40.0, 0.0), (x + 40, -40.0, 0.0), (x + 40, 40.0, 0.0), (x - 40, 40.0, 0.0))
    center = (x, 0.0, 0.0)
    return SimArea(i, center, 0, corners, None, hiding_spots=(center,) * len(spots), hiding_spot_flags=spots)


def _stage(index: int, zone: tuple[int, ...], attack_spawn: int, defend_spawn: int) -> SimStage:
    return SimStage(
        index,
        SimObjective("capture_zone", (CENTRES[zone[0]], 0.0, 0.0), zone),
        SimZone("a", ATTACK, ((CENTRES[attack_spawn], 0.0, 0.0),), (attack_spawn,)),
        SimZone("d", DEFEND, ((CENTRES[defend_spawn], 0.0, 0.0),), (defend_spawn,)),
    )


def _hold_map(
    zone: tuple[int, ...] = (1,),
    spots: dict[int, tuple[int, ...]] | None = None,
    hidden: tuple[int, int] | None = None,
    apart: int = 0,
) -> SimMap:
    """The corridor, where every area sees every other one but the two of `hidden`, and none the area `apart`."""
    areas = tuple(_area(i, (spots or {}).get(i, ())) for i in sorted(CENTRES))
    edges = tuple(
        SimEdge(s, t, abs(CENTRES[s] - CENTRES[t]), abs(CENTRES[s] - CENTRES[t]) / 220, "walk")
        for s in range(1, 7)
        for t in (s - 1, s + 1)
        if 1 <= t <= 6
    )
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i and {i, j} != set(hidden or ()) and apart not in (i, j)] for i in ids}
    stages = (_stage(0, zone, 6, 2), _stage(1, (6,), 1, 5))
    return with_rays_like_nav(SimMap("hold_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


# The policy with the map's tables as an input, not as constants of the program: every map of this file then shares one
# compiled program for each set of inputs, so the file traces and loads a few programs instead of some for every case.
_defend = jax.jit(lambda tables, *call: stock_defenders(tables)(*call))


def _with_second(obs: TeamObservations, area: int, seen_by: tuple[int, ...]) -> TeamObservations:
    """The same with a second attacker, agent 4, in this area."""
    facts = obs.stock
    assert facts is not None
    own = (
        "killed_by",
        "health",
        "lit_time",
        "lit_user",
        "flashed",
        "kit_class",
        "halt",
        "view",
        "aim_punch",
        "path_left",
        "leaps",
    )
    pairs = ("agent_ahead", "agent_open")
    wide = {
        name: jnp.concatenate([value, value[:, :1]], axis=1) if name in pairs else jnp.concatenate([value, value[:1]])
        for name, value in facts._asdict().items()
        if value is not None and name not in (*own, "view_walled", "sees_teammate", "danger_seen", "danger_away")
    }
    positions = jnp.concatenate([obs.positions, jnp.asarray([[CENTRES[area], 0.0, 0.0]], jnp.float32)])
    wide |= {
        "agent_area": wide["agent_area"].at[4].set(area),
        "agent_eyes": positions + jnp.asarray([0.0, 0.0, 64.0]),
        "danger_seen": jnp.zeros((3, 5 * DANGERS), jnp.bool_),
        "danger_away": jnp.full((3, 5 * DANGERS), jnp.inf),
    }
    sees = jnp.asarray([[p in seen_by] for p in range(3)])
    return obs._replace(
        stock=facts._replace(**wide),
        positions=positions,
        enemies=jnp.concatenate([obs.enemies, sees], axis=1),
        squared_distance=agent_squared_distances(positions)[jnp.asarray(DEFENDERS)],
    )


class _Bots:
    """The three stock defenders of one round, called one decision at a time. Each stands in the area of `nav`, the
    attacker (one, far away unless placed) where `attacker` says, and nothing happens unless a call says so."""

    def __init__(
        self, sim: SimMap, seed: int = 0, nav: tuple[int, ...] = (2, 3, 4), throw: Any = None, **params: float
    ) -> None:
        self.fn: Any = functools.partial(_defend, stock_tables(sim, throw))
        self.params = stock_params("default", **params)
        self.state: StockState = stock_state(3, 4)
        self.key = jax.random.key(seed)
        self.nav = list(nav)
        self.shot = (-np.inf, -1)
        self.own_shot = -np.inf
        # The key of the round, for the server's clock; None: the clock starts with the round.
        self.round_key: Any = None

    def begins(self, start: float, **call: Any) -> tuple[float, Any]:
        """Calls ten times a second from `start` on until the first bot attacks: the time of that call, and its orders.
        It thinks a few times before it does (`THINK`)."""
        for step in range(15):
            now = start + step / 10
            orders = self.call(now, **call)
            if bool(self.state.attacks[0]):
                return now, orders
        raise AssertionError("the bot begins no attack")

    def all_begin(self, start: float, **call: Any) -> tuple[float, Any]:
        """The same for the three bots together, which all see the attacker."""
        for step in range(15):
            now = start + step / 10
            orders = self.call(now, seen_by=(0, 1, 2), **call)
            if bool(self.state.attacks.all()):
                return now, orders
        raise AssertionError("not every bot begins an attack")

    def call(
        self,
        time: float,
        *,
        attacker: int = 6,
        seen_by: tuple[int, ...] = (),
        alive: tuple[bool, ...] = (True, True, True),
        health: tuple[float, ...] = (100.0, 100.0, 100.0),
        fires_at: int | None = None,
        gun: float = 2400.0,
        silenced: bool = False,
        ahead: bool = False,
        open_line: bool = False,
        mates: bool = False,
        stage: int = 0,
        counterattack: bool = False,
        moved: float = 0.0,
        light: float = 1.0,
        target_light: float | None = None,
        suppression: float | None = None,
        lit_by: tuple[int, ...] = (),
        flashed: tuple[int, ...] = (),
        empty: bool = False,
        holders: tuple[int, ...] = (),
        suppresses: float = np.nan,
        grenades: tuple[int, ...] | None = None,
        rounds: float | None = None,
        reloading: bool = False,
        danger: tuple[bool, float] = (False, np.inf),
        halt: int | None = None,
        knife: bool = False,
        view: tuple[float, float] | None = None,
        aim_punch: float | None = None,
        crouched: tuple[int, ...] = (),
        attacks: str | None = None,
        respawned: tuple[int, ...] = (),
        path_left: float | None = None,
        leaps: bool = False,
        walled: bool | None = None,
        spawns: int = 0,
        second: tuple[int, tuple[int, ...]] | None = None,
        facing: float | None = None,
        sprints: bool = False,
        killed: tuple[int, ...] = (),
        walls: tuple[Any, ...] | None = None,
        turns: bool = False,
    ) -> Any:
        """`turns`: the bots find a new path only in their turns, as in a round; else every call gives each its turn."""
        if not turns:
            self.state = self.state._replace(turns_from=jnp.float32(jnp.nan))
        positions = np.zeros((4, 3), np.float32)
        positions[ATTACKER, 0] = CENTRES[attacker] + moved
        for p, area in zip(DEFENDERS, self.nav, strict=True):
            positions[p, 0] = CENTRES[area]
        enemies = np.zeros((3, 4), bool)
        for p in seen_by:
            enemies[p, ATTACKER] = True
        if fires_at is not None:
            self.shot = (time, fires_at)
        facts = StockFacts(
            agent_alive=jnp.asarray([True, *alive]),
            round_key=self.round_key,
            agent_eyes=jnp.asarray(positions + np.array([0.0, 0.0, 64.0], np.float32)),
            agent_area=jnp.asarray([attacker, *self.nav], jnp.int32),
            health=jnp.asarray(health, jnp.float32),
            shot_time=jnp.asarray([self.shot[0], *[self.own_shot] * 3], jnp.float32),
            shot_target=jnp.asarray([self.shot[1], -1, -1, -1], jnp.int32),
            gun_range=jnp.full(4, gun, jnp.float32),
            gun_silenced=jnp.full(4, silenced),
            agent_ahead=jnp.full((3, 4), ahead),
            agent_open=jnp.full((3, 4), open_line),
            sees_teammate=jnp.full((3, 3), mates) & ~jnp.eye(3, dtype=bool),
            agent_light=jnp.full(4, light).at[ATTACKER].set(light if target_light is None else target_light),
            agent_stance=jnp.asarray([0, *(int(p in crouched) for p in range(3))], jnp.int32),
            agent_body=jnp.full(4, jnp.nan if facing is None else facing, jnp.float32),
            lit_time=jnp.asarray([time if p in lit_by else -1.0 for p in range(3)], jnp.float32),
            lit_user=jnp.asarray([ATTACKER if p in lit_by else -1 for p in range(3)], jnp.int32),
            flashed=jnp.asarray([p in flashed for p in range(3)]),
            kit_class=jnp.asarray([SHARPSHOOTER if p in holders else -1 for p in range(3)], jnp.int32),
            gun_suppresses=jnp.full(4, suppresses, jnp.float32),
            # For the first bot alone: whether it sees the one grenade, and how far away that is.
            danger_seen=jnp.zeros((3, 4 * DANGERS), bool).at[0, 0].set(danger[0]),
            danger_away=jnp.full((3, 4 * DANGERS), jnp.inf).at[0, 0].set(danger[1]),
            halt=None if halt is None else jnp.full(3, halt, jnp.int32),
            view=None if view is None else jnp.tile(jnp.asarray(view, jnp.float32), (3, 1)),
            aim_punch=None if aim_punch is None else jnp.full(3, aim_punch, jnp.float32),
            path_left=None if path_left is None else jnp.full(3, path_left, jnp.float32),
            leaps=jnp.full(3, leaps),
            view_walled=None if walled is None else jnp.full(3, walled),
            agent_spawns=jnp.asarray([spawns, 0, 0, 0], jnp.int32),
            agent_sprints=jnp.asarray([sprints, False, False, False]),
            killed_by=jnp.asarray([ATTACKER if p in killed else -1 for p in range(3)], jnp.int32),
            walls=walls,
            gun_attacks=None if attacks is None else jnp.tile(jnp.asarray(BOT_ATTACK_RANGES[attacks]), (4, 1)),
            gun_moves=None
            if attacks not in BOT_ATTACK_MOVES
            else jnp.tile(jnp.asarray(BOT_ATTACK_MOVES[attacks]), (4, 1)),
        )
        obs = TeamObservations(
            time=jnp.float32(time),
            players=jnp.asarray(DEFENDERS, jnp.int32),
            active=jnp.bool_(True),
            alive=jnp.asarray(alive),
            positions=jnp.asarray(positions),
            nav_area=jnp.asarray(self.nav, jnp.int32),
            enemies=jnp.asarray(enemies),
            squared_distance=agent_squared_distances(jnp.asarray(positions))[jnp.asarray(DEFENDERS)],
            objective_index=jnp.int32(stage),
            counterattack=jnp.bool_(counterattack),
            stock=facts,
            suppression=None if suppression is None else jnp.full(3, suppression),
            explosives=None if grenades is None else jnp.tile(jnp.asarray(grenades, jnp.int32), (3, 1)),
            respawned=jnp.asarray([p in respawned for p in range(3)]),
        )
        if empty:
            obs = obs._replace(
                ammo_estimate=jnp.zeros(3),
                magazines=jnp.full(3, 3, jnp.int32),
                magazine_size=jnp.full(3, 30),
                reloading=jnp.zeros(3, jnp.bool_),
            )
        if knife:
            obs = obs._replace(
                best_gun=jnp.zeros(3, jnp.int32), swing_reach=jnp.full(3, 48.0), agent_area=facts.agent_area
            )
        if rounds is not None:
            obs = obs._replace(
                ammo_estimate=jnp.full(3, rounds),
                magazines=jnp.full(3, 3, jnp.int32),
                magazine_size=jnp.full(3, 30, jnp.int32),
                reloading=jnp.full(3, reloading),
            )
        if second is not None:
            obs = _with_second(obs, *second)
        orders, self.state = self.fn(obs, self.state, self.params, jax.random.fold_in(self.key, round(time * 10)))
        return orders

    @property
    def mode(self) -> list[int]:
        return [int(m) for m in self.state.mode]

    def list_places(self, *places: tuple[int, int, float]) -> None:
        """Gives every bot these places to look at: the area, the rank and when it is out of date."""
        for name, column in zip(("places", "place_ranks", "place_until"), zip(*places, strict=True), strict=True):
            before = getattr(self.state, name)
            row = before.at[:, : len(places)].set(jnp.asarray(column, before.dtype))
            self.state = self.state._replace(**{name: row})

    def forget_places(self) -> None:
        """Empties the lists. An attacker in area 6 stands in the zone of area 5, so the bots begin with that one."""
        self.state = self.state._replace(places=jnp.full_like(self.state.places, -1))

    @property
    def listed(self) -> list[int]:
        """The places the first bot is to look at, the first one first."""
        return [int(a) for a in self.state.places[0] if a >= 0]


# A time in a slot of `idle_draw` in which bots 1, 2 and 3 all stand still, and one in which bot 1 guards.
def _slot(guards: bool) -> float:
    for slot in range(1, 200):
        draws = [float(idle_draw(jnp.int32(p), jnp.float32(slot * IDLE_SLOT))) for p in DEFENDERS]
        if (draws[0] < 0.5) if guards else min(draws) >= 0.5:
            return slot * IDLE_SLOT
    raise AssertionError


QUIET = _slot(guards=False)


def test_the_policy_plays_the_numbers_read_from_the_game() -> None:
    defaults = {STOCK_CVARS[n]: pair[0] for n, pair in STOCK_SETTINGS.items()}
    assert defaults == READS["settings"]
    j = jaxstock
    played = {
        "aim": {
            "far_range": j.AIM_FAR,
            "head_error": j.HEAD_ERROR,
        },
        "fire": {"steady": [list(p) for p in j.STEADY], "point_blank": j.POINT_BLANK},
        "head": {"still": j.HEAD_STILL, "renews": list(j.HEAD_RENEWS)},
        "retreat": {"arousal": j.SCARED, "lasts": j.SCARED_LOOK_LASTS},
        "view_kick": {"multiplier": level0recoil.BOT_VIEW_KICK[0], "seconds": level0recoil.KICK_TIME},
        "sights": {"holds": j.SIGHTS_HOLD, "look": j.SIGHTS_LOOK, "part": j.SIGHTS_PART},
        "looks": {"lasts": j.LOOK_LASTS, "settles": j.LOOK_SETTLES, "asked": j.LOOK_ASKED, "on": j.LOOK_ON},
        "head_speed": {
            "combat": j.HEAD_SPEED[0],
            "calm": j.HEAD_SPEED[1],
            "starts": jaxmotor.HEAD_STARTS,
            "slows": jaxmotor.HEAD_SLOWS,
            "slowest": jaxmotor.HEAD_SLOWEST,
            "pitch": jaxmotor.HEAD_PITCH,
        },
        "hearing": {
            "shot_chance": j.SHOT_CHANCE,
            "shot_range": j.SHOT_RANGE,
            "shot_wait": j.SHOT_WAIT,
            "shot_seen": list(j.SHOT_SEEN),
            "shot_open": list(j.SHOT_OPEN),
            "step_every": stepperception.STEP_EVERY,
            "step_radius": stepperception.STEP_RADIUS,
            "step_speed": stepperception.STEP_SPEED,
            "step_wait": list(j.STEP_WAIT),
            "death_chance": j.DEATH_CHANCE,
            "hit_range": j.HIT_RANGE,
            "keeps_aim": j.KEEPS_AIM,
            "look_hit": j.LOOK_HIT,
            "look_shot": j.LOOK_SHOT,
            "look_steps": stepperception.LOOK_STEPS,
            "combat_for": j.COMBAT_FOR,
        },
        "sharing": {
            "forget": FORGET,
        },
        "retake": {"hunt_from": list(HUNT_FROM), "spot_wait": list(j.SPOT_WAIT)},
        "arousal": {
            "every": j.AROUSAL_EVERY,
            "suppressed": j.SUPPRESSED,
            "fired_lately": j.FIRED_LATELY,
            "in_combat": j.IN_COMBAT,
            "rises_suppressed": j.AROUSAL_SUPPRESSED,
            "rises_fire": j.AROUSAL_FIRE,
            "rises_combat": j.AROUSAL_COMBAT,
            "falls": j.AROUSAL_FALLS,
            "middle": j.AROUSAL_MIDDLE,
        },
        "guard": {"seconds": list(GUARD_SECONDS), "leave": list(LEAVE_GUARD)},
        "places": {
            "most": j.PLACES,
            "apart": j.PLACE_APART,
            "seconds": j.PLACE_FOR,
            "done_within": j.PLACE_DONE,
            "ranks": {
                "hunt": j.HUNT_RANK,
                "footsteps": j.STEP_RANK,
                "light": j.LIGHT_RANK,
                "lost_enemy": j.LOST_RANK,
                "death": j.DEATH_RANK,
                "shot": j.SHOT_RANK,
                "point": j.POINT_RANK,
            },
        },
        "hold": {
            "class": j.HOLDER,
            "reach": j.SPOT_REACH,
            "drop": j.SPOT_DROP,
            "slot": HOLD_SLOT,
            "leaves": HOLD_LEAVES,
        },
        "rockets": {
            "nearest": j.ROCKET_NEAREST,
            "grace": j.ROCKET_GRACE,
            "aim": j.ROCKET_AIM,
            "limit": j.ROCKET_LIMIT,
            "after": j.ROCKET_AFTER,
        },
        "spawn_grace": j.SPAWN_GRACE,
        "suppress": {
            "hip_range": BOT_SUPPRESSES,
            "known": j.SUPPRESS_KNOWN,
            "seconds": list(j.SUPPRESS_SECONDS),
            "break": j.SUPPRESS_BREAK,
            "swing": [list(p) for p in j.SWING],
            "noise": j.SWING_NOISE,
            "width": j.SUPPRESS_WIDE,
            "recent": j.CALM,
            "last_rounds": j.LAST_ROUNDS,
        },
        "chase": {"seconds": j.CHASE_AFTER},
        "view": {
            "still_speed": j.VIEW_STILL,
            "stood": j.VIEW_STOOD,
            "again": j.VIEW_AGAIN,
            "ahead": VIEW_AHEAD,
            "pitch_reach": j.VIEW_PITCH,
            "yaw": j.VIEW_YAW,
            "far": j.VIEW_FAR,
            "up": j.VIEW_UP,
            "seconds": j.VIEW_LOOK,
        },
        "grenades": {
            "name_after": j.NAME_AFTER,
            "named_for": j.NAMED_FOR,
            "named_radius": j.NAMED_RADIUS,
            "point_for": j.POINT_FOR,
            "point_radius": j.POINT_RADIUS,
            "around_radius": j.AROUND_RADIUS,
            "think_every": list(j.THINK_EVERY),
            "throw_from": j.THROW_FROM,
            "aims_at": j.AIMS_AT,
            "range": j.THROW_RANGE,
            "mate_margin": j.MATE_MARGIN,
            "again": j.THROW_AGAIN,
        },
        "toss": {
            "directions": j.TOSS_WAYS,
            "rise": j.TOSS_RISE,
            "speed": j.TOSS_SPEED,
            "gravity": j.TOSS_FALL,
            "near": j.TOSS_NEAR,
            "cover_looks": j.COVER_LOOKS,
        },
        "grenade_flight": {"within": j.FLEE_WITHIN, "cover_for": j.COVER_FOR},
        "cover": {
            "low_rounds": j.LOW_ROUNDS,
            "unseen_low_rounds": j.UNSEEN_LOW_ROUNDS,
            "cover_for": j.COVER_FOR,
            "search": j.COVER_SEARCH,
            "tries": j.COVER_TRIES,
            "listed": j.COVER_LISTED,
        },
        "fire_drop": {
            "from": j.DROPS_FIRE_FROM,
            "low": list(j.DROP_LOW),
            "high": list(j.DROP_HIGH),
            "factors": list(j.DROP_FACTORS),
        },
        "retreat_open": {
            "lasts": j.RETREAT_FOR,
            "length": j.RETREAT_LENGTH,
            "cover_kept": j.SPOT_KEPT,
        },
        "attack_ranges": {name: list(ranges) for name, ranges in BOT_ATTACK_RANGES.items()},
    }
    assert played == {group: READS[group] for group in played}


def test_our_servers_values_are_those_of_the_engine_checks_and_the_ledger_names_every_setting() -> None:
    ours = {name: float(value) for name, value in BOT_SETTINGS}
    # The engine-check runs leave out the settings of hearing and of callouts.
    checked = {n: c for n, c in STOCK_CVARS.items() if not c.startswith(("ins_bot_", "bot_hearing_")) and c in ours}
    # No cfg sets the others, so they stay the game's.
    unset = {n for n, c in STOCK_CVARS.items() if not c.startswith(("ins_bot_", "bot_hearing_")) and c not in ours}
    assert unset == {"dark_amount", "dark_near", "light_low", "light_medium", "turn_fight", "turn_idle", "newthreat"}
    assert {n: PLUGIN_SETTINGS[n] for n in unset} == {n: STOCK_SETTINGS[n][0] for n in unset}
    assert {n: PLUGIN_SETTINGS[n] for n in checked} == {n: ours[c] for n, c in checked.items()}
    rows = " ".join(str(r["value"]) for r in ledger.load() if r["id"].startswith("stock_bot.") and r["implemented_at"])
    assert set(STOCK_CVARS) == set(STOCK_SETTINGS)
    # The settings that the played rows give as a pair are those that the policy reads.
    assert set(re.findall(r"`(\w+)` -?[\d.]+, -?[\d.]+", rows)) == set(STOCK_CVARS.values())


def test_a_third_of_the_idle_slots_send_a_bot_to_guard_a_spawn_point() -> None:
    times = jnp.arange(0.0, 4000.0, IDLE_SLOT)
    share = np.mean([np.asarray(idle_draw(jnp.int32(p), times) < 0.5).mean() for p in range(1, 16)])
    assert 0.31 < share < 0.36
    # One draw holds for the whole slot.
    assert float(idle_draw(jnp.int32(3), jnp.float32(8.0))) == float(idle_draw(jnp.int32(3), jnp.float32(11.9)))


def test_a_round_begins_with_new_bots_that_did_not_choose_a_place_in_the_freeze_before() -> None:
    def leave(time: float) -> float:
        found = []
        for seed in range(30):
            bots = _Bots(_hold_map(), seed, nav=(3, 3, 3))
            bots.call(time)
            found += [m == GUARD for m in bots.mode]
        return float(np.mean(found))

    # The whole bot team spawns again as the freeze ends, so only the slot that the round begins in counts.
    slots = float(np.mean([idle_draw(jnp.int32(p), jnp.float32(0.1)) < 0.5 for p in DEFENDERS]))
    assert leave(0.1) == pytest.approx(slots)
    assert leave(QUIET) == 0.0


def test_in_each_round_other_bots_go_on_guard_first() -> None:
    first = []
    for seed in range(40):
        bots = _Bots(_hold_map(), 0, nav=(3, 3, 3))
        bots.round_key = jax.random.PRNGKey(seed)
        bots.call(0.1)
        first.append([m == GUARD for m in bots.mode])
        at = server_clock(bots.round_key) + 0.1
        assert first[-1] == [bool(idle_draw(jnp.int32(p), at) < 0.5) for p in DEFENDERS]
    # Each of the bots guards in some rounds and stands in others, and not all of them together.
    assert ((np.sum(first, axis=0) > 0) & (np.sum(first, axis=0) < 40)).all()
    assert len({tuple(f) for f in first}) > 2


def test_a_bot_with_nothing_to_do_stands_still_and_then_guards_a_spawn_point_for_5_to_15_seconds() -> None:
    bots = _Bots(_hold_map(), nav=(3, 3, 3))
    orders = bots.call(QUIET)
    assert bots.mode == [IDLE, IDLE, IDLE]
    assert list(orders.move_area) == [3, 3, 3]
    start = _slot(guards=True)
    assert int(bots.call(start).move_area[0]) == 2
    bots.nav[0] = 2
    bots.call(start + 0.1)
    stay = float(bots.state.leave_at[0]) - (start + 0.1)
    assert GUARD_SECONDS[0] - 1e-3 <= stay <= GUARD_SECONDS[1] + 1e-3
    assert int(bots.call(start + 0.2).stance[0]) == STANCES.index("crouch")


def test_attackers_in_the_zone_draw_the_idle_bots_to_it() -> None:
    bots = _Bots(_hold_map(zone=(1, 2)))
    orders = bots.call(QUIET, attacker=1)
    assert bots.mode == [LOOK] * 3
    assert set(np.asarray(orders.move_area).tolist()) <= {1, 2}


def test_a_guard_leaves_for_the_contested_zone_within_8_seconds() -> None:
    start = _slot(guards=True)
    waits = []
    for seed in range(6):
        bots = _Bots(_hold_map(), seed, nav=(2, 3, 3))
        bots.call(start)
        assert bots.mode[0] == GUARD
        t = start
        while bots.mode[0] == GUARD:
            t += 0.5
            bots.call(t, attacker=1)
        waits.append(t - start)
    assert max(waits) <= LEAVE_GUARD[1] + 1.0
    assert min(waits) < GUARD_SECONDS[0]


def test_a_sharpshooter_holds_the_hidden_spots_around_the_point_and_never_one_inside_it() -> None:
    def held(spots: dict[int, tuple[int, ...]]) -> dict[int, float]:
        holds = stock_tables(_hold_map(spots=spots)).holds
        count = int((np.asarray(holds.areas[0]) >= 0).sum())
        running = np.asarray(holds.running[0])[:count]
        return dict(
            zip(np.asarray(holds.areas[0])[:count].tolist(), np.diff(running, prepend=0.0).tolist(), strict=True)
        )

    # The point is area 1. Area 2 lies next to it, and area 3 is 1000 units farther.
    assert held({1: (HIDDEN,), 2: (HIDDEN, EXPOSED, HIDDEN), 3: (HIDDEN,)}) == {2: 2.0}
    assert held({2: (EXPOSED,)}) == {2: 1.0}, "an exposed spot counts only when there is no other"
    assert held({3: (HIDDEN,)}) == {}


def test_a_sharpshooter_crouches_at_its_spot_and_leaves_it_only_for_an_enemy_in_sight() -> None:
    bots = _Bots(_hold_map(spots={2: (HIDDEN,)}), nav=(3, 3, 3))
    orders = bots.call(QUIET, holders=(0, 1))
    assert bots.mode == [HOLD, HOLD, IDLE]
    assert np.asarray(orders.move_area).tolist() == [2, 2, 3]
    bots.nav[:2] = [2, 2]
    # A shot close by, for which most other bots go and look, and an enemy that a teammate calls out.
    for k in range(1, 120):
        orders = bots.call(
            QUIET + k, attacker=3, fires_at=1, seen_by=(2,) if k > 60 else (), mates=True, holders=(0, 1)
        )
        assert bots.mode[:2] == [HOLD, HOLD]
        assert np.asarray(orders.move_area)[:2].tolist() == [2, 2]
        assert np.asarray(orders.stance)[:2].tolist() == [STANCES.index("crouch")] * 2
    assert bots.mode[2] == COMBAT
    bots.call(QUIET + 120.0, attacker=3, seen_by=(0,), holders=(0, 1))
    assert bots.mode[:2] == [COMBAT, HOLD]


def test_a_sharpshooter_leaves_a_contested_point_at_one_in_8_seconds_in_a_fifth_of_the_slots() -> None:
    slots = np.arange(1.0, 400.0) * HOLD_SLOT
    thinks = np.asarray(idle_draw(jnp.int32(DEFENDERS[0]), jnp.asarray(slots), HOLD_SLOT)) < HOLD_LEAVES
    assert 0.17 < thinks.mean() < 0.22

    def left(start: float, seed: int) -> bool:
        bots = _Bots(_hold_map(spots={2: (HIDDEN,)}), seed, nav=(2, 3, 3))
        bots.call(start, holders=(0,))
        assert bots.mode[0] == HOLD
        for k in range(1, 16):
            orders = bots.call(start + k * 0.5, attacker=1, holders=(0,))
            if bots.mode[0] != HOLD:
                assert bots.mode[0] == LOOK
                assert int(orders.move_area[0]) == 1, "it goes to the zone"
                return True
        return False

    assert not any(left(float(slots[~thinks][0]), seed) for seed in range(5))
    share = np.mean([left(float(slots[thinks][0]), seed) for seed in range(40)])
    # 7.5 seconds at one in 8 seconds.
    assert share == pytest.approx(1.0 - np.exp(-7.5 / 8.0), abs=0.2)


def test_a_bot_fights_who_it_sees_and_goes_after_them_when_its_attack_is_over() -> None:
    # A bot turns to an enemy once it has recognised them, here at once.
    bots = _Bots(_hold_map(), recognise=0.0)
    bots.begins(QUIET, attacker=5, seen_by=(0,))
    assert bots.mode[0] == COMBAT
    # One that it has known for less than a second it would go after at once.
    last = QUIET + 1.5
    orders = bots.call(last, attacker=5, seen_by=(0,))
    # It advances: the attacker is beyond the desired range of its gun.
    assert (int(orders.aim_agent[0]), int(orders.move_area[0])) == (ATTACKER, 5)
    # The attacker walks on unseen: the bot knows the area it saw last, not the new one. Its attack goes on for half a
    # second, and the fight asks a few thinks after that.
    chased = [bots.call(last + step / 10, attacker=3) and int(bots.state.chased[0]) for step in range(1, 11)]
    assert chased.index(ATTACKER) in range(4, 8)
    assert int(bots.call(last + 1.1, attacker=3).move_area[0]) == 5
    # There it finds nobody. It forgets them 5 s after it last saw them.
    bots.nav[0] = 5
    bots.call(last + CHASE_AFTER - 0.1, attacker=3)
    assert bots.mode[0] == COMBAT
    bots.call(last + CHASE_AFTER, attacker=3)
    assert bots.mode[0] != COMBAT


def test_a_bot_waits_5_seconds_before_it_goes_after_an_enemy_it_never_saw() -> None:
    # It has heard of the attacker for longer than a second when it recognises them, and there is no line to them.
    bots = _Bots(_hold_map(), recognise=2.0)
    chased = []
    for step in range(90):
        bots.state = bots.state._replace(known_at=bots.state.known_at.at[0, ATTACKER].set(QUIET + step / 10))
        bots.state = bots.state._replace(where=bots.state.where.at[0, ATTACKER].set(5))
        bots.call(QUIET + step / 10, attacker=5)
        chased.append(int(bots.state.chased[0]))
    assert chased.index(ATTACKER) in range(64, 78)


def test_a_flash_stops_a_bot_and_it_aims_anew_afterwards() -> None:
    # The other bot stands at a hiding spot, so it reloads there.
    bots = _Bots(_hold_map(spots={3: (1,)}))
    # Long enough in sight that both fire.
    t = QUIET
    for _ in range(100):
        orders = bots.call(t, attacker=5, seen_by=(0, 1))
        t += 0.1
        if orders.fire[0] and orders.fire[1]:
            break
    assert bool(orders.fire[0])
    # It advances on its enemy, and nothing ends that walk while the flash stops it.
    task, walk_to = bots.mode[0], int(bots.state.walk_to[0])
    assert walk_to == 5
    stopped = bots.call(t, attacker=5, seen_by=(0, 1), flashed=(0,), empty=True)
    assert (bool(stopped.fire[0]), int(stopped.aim_agent[0]), int(stopped.move_area[0])) == (False, -1, walk_to)
    assert stopped.reload[:2].tolist() == [False, True], "both guns are empty"
    assert int(stopped.aim_agent[1]) == ATTACKER, "the other bot fights on"
    assert bots.mode[0] == task
    _, after = bots.begins(t + 0.1, attacker=5, seen_by=(0, 1))
    assert int(after.aim_agent[0]) == ATTACKER
    assert not bool(after.fire[0]), "it waits before its first shot again"


def test_a_flashed_bot_does_not_turn_to_who_hit_it() -> None:
    def turns(flashed: tuple[int, ...]) -> bool:
        bots = _Bots(_hold_map())
        bots.call(QUIET, attacker=5, open_line=True)
        hit = bots.call(
            QUIET + 0.1, attacker=5, fires_at=1, health=(60.0, 100.0, 100.0), open_line=True, flashed=flashed
        )
        return bool(hit.look[0, 0] > 0.0)

    assert turns(())
    assert not turns((0,))


def _suppresses(bots: _Bots, seen: float, hip: float, **call: Any) -> list[bool]:
    """Bot 1 sees the attacker in area 3 for `seen` seconds and loses them: whether it fires at the place in each of the
    next 100 decisions."""
    start = QUIET
    for step in range(round(seen * 10) + 1):
        orders = bots.call(start + step / 10, attacker=3, seen_by=(0,), suppresses=hip)
        assert bool(jnp.isnan(orders.suppress_at[0, 0]))
    lost = start + round(seen * 10) / 10
    return [
        not bool(jnp.isnan(bots.call(lost + step / 10, attacker=5, suppresses=hip, **call).suppress_at[0, 0]))
        for step in range(1, 101)
    ]


def test_a_bot_fires_at_the_place_where_it_lost_an_enemy_for_3_to_6_seconds() -> None:
    bots = _Bots(_hold_map())
    fires = _suppresses(bots, 1.5, 480.0)
    # The place is 1,000 units away, beyond the hip-fire range, so it begins when its attack is over, half a second
    # after the loss. It may begin again within the setting's 2 s after the loss, which are over by then.
    begins = fires.index(True)
    ends = fires.index(False, begins)
    assert 4 <= begins <= 6
    assert 30 <= ends - begins <= 60
    assert not any(fires[ends:])


def test_a_bot_that_chases_the_enemy_it_lost_does_not_fire_at_the_place() -> None:
    def fires(seen: float) -> tuple[bool, bool]:
        bots = _Bots(_hold_map(), suppress_seen=0.25)
        shots = _suppresses(bots, seen, 480.0)
        return any(shots), int(bots.state.chased[0]) >= 0

    # When its attack is over the bot has known the first enemy for less than a second, so it goes after them. It has
    # seen both long enough for the fire.
    assert fires(0.3) == (False, True)
    assert fires(1.0)[0]


def test_what_keeps_a_bot_from_firing_at_a_lost_enemys_place() -> None:
    # A rifle with controlled fire, an enemy seen for less than the setting's second, and a place in hip-fire range.
    assert not any(_suppresses(_Bots(_hold_map()), 1.5, np.nan))
    assert not any(_suppresses(_Bots(_hold_map()), 0.5, 480.0))
    # The enemy themself is meant with that range, at area 5, and not the place at 1,000 units.
    assert any(_suppresses(_Bots(_hold_map()), 1.5, REACH - 1010.0))
    near = REACH + 1000.0
    assert not any(_suppresses(_Bots(_hold_map()), 1.5, near))
    # Such a bot goes after its enemy, so our servers' 5 s do not bring the fire once the range counts no more.
    assert not any(_suppresses(_Bots(_hold_map(), suppress_for=5.0), 1.5, near))
    # Where it knew them it asks again. With less than a fifth of the magazine left it begins after the setting's time
    # too, but not with more.
    assert _suppresses(_Bots(_hold_map(), nav=(3, 3, 4)), 1.5, near, rounds=5.0).index(True) in range(28, 34)
    assert not any(_suppresses(_Bots(_hold_map(), nav=(3, 3, 4)), 1.5, near, rounds=7.0))


def test_a_bot_that_fires_at_a_place_goes_on_with_its_walk_and_stops_a_second_after_an_enemy_shows_up() -> None:
    bots = _Bots(_hold_map())
    for step in range(16):
        bots.call(QUIET + step / 10, attacker=3, seen_by=(0,), suppresses=480.0)
    # Its attack goes on for half a second after the loss, and advances on them.
    for step in range(16, 23):
        orders = bots.call(QUIET + step / 10, attacker=5, suppresses=480.0)
        if step == 19:
            assert (int(orders.move_area[0]), bool(jnp.isnan(orders.suppress_at[0, 0]))) == (walk := 3, True)
    np.testing.assert_allclose(orders.suppress_at[0], (CENTRES[3], 0.0, 0.0))
    assert (int(orders.move_area[0]), int(orders.aim_agent[0]), bool(orders.fire[0])) == (walk, -1, False)
    # The aim swings by at most 37 units to the side and 21 up.
    assert (np.abs(np.tan(np.radians(orders.aim_error[0])) * 1000.0) <= (37.0, 21.0)).all()
    shown = [
        bots.call(QUIET + 2.3 + step / 10, attacker=5, seen_by=(0,), suppresses=480.0).suppress_at[0, 0]
        for step in range(12)
    ]
    assert [bool(jnp.isnan(x)) for x in shown] == [False] * 11 + [True]


def test_a_bot_fires_at_the_place_of_the_enemy_of_its_fight_while_another_one_shows_up() -> None:
    bots = _Bots(_hold_map(), suppress_for=5.0)
    bots.state = stock_state(3, 5)
    for step in range(16):
        bots.call(QUIET + step / 10, attacker=3, seen_by=(0,), suppresses=480.0, second=(5, ()))
    # The first one goes out of view for good, the second one comes into view 0.4 s later, farther away.
    places = []
    for step in range(16, 32):
        shows = (0,) if step >= 19 else ()
        orders = bots.call(QUIET + step / 10, attacker=6, suppresses=480.0, second=(5, shows))
        places.append(float(orders.suppress_at[0, 0]))
        assert int(orders.aim_agent[0]) != 4 or np.isnan(places[-1])
    fires = [not np.isnan(x) for x in places]
    begins = fires.index(True)
    assert begins in range(4, 8), "it doesn't wait until nobody is in view"
    assert places[begins] == CENTRES[3], "the place where it lost the first one"
    # The second one is in view for over a second then.
    assert fires.index(False, begins) in range(13, 16)


def test_the_eyes_choose_the_worst_enemy_and_not_the_nearest_in_view() -> None:
    def scores(**facts: Any) -> list[float]:
        seen = {}
        bots = _Bots(_hold_map())
        bots.fn = lambda obs, *_: (seen.setdefault("obs", obs), bots.state)
        bots.call(QUIET, attacker=2, second=(4, (0,)))
        obs = seen["obs"]
        obs = obs._replace(stock=obs.stock._replace(**facts))
        return [float(x) for x in _menace(obs, obs.stock, obs.enemies)[0][0, jnp.asarray([ATTACKER, 4])]]

    away = jnp.zeros(5, jnp.float32)  # everybody faces along the x axis, away from the bot at its low end
    # The bot stands at 1,000: one is there, out of sight, the other is 2,000 away and in view. Points for the distance
    # to them, for its share of the range between 1,200 and 4,800, for the danger with the share for an open line.
    unseen, seen = scores(agent_body=away)
    assert unseen == pytest.approx(100.0 + 5.0 * (1.0 - 1200.0 / 3600.0) + 2.0)
    assert seen == pytest.approx(5.0 * (1.0 - 800.0 / 3600.0) + 2.0 * (1.0 + 1.25))
    # One that faces the bot and fired just now: the danger ends at 10.
    fired = jnp.asarray([-np.inf] * 4 + [QUIET - 0.5], jnp.float32)
    _, fires = scores(agent_body=away.at[4].set(np.pi), shot_time=fired)
    assert fires == pytest.approx(5.0 * (1.0 - 800.0 / 3600.0) + 1.0 + 9.0 * (1.0 + 2.0 + 1.25))


@pytest.mark.parametrize(
    ("away", "old_fires", "new_fires", "line", "since", "exchanges"),
    [
        (1000.0, False, False, True, 1.0, False),
        (1600.0, False, False, True, 1.0, True),  # too far
        (1600.0, True, False, True, 1.0, False),  # but it fires at the bot
        (1600.0, True, True, True, 1.0, False),
        (1000.0, False, True, True, 1.0, True),  # the new one fires at the bot
        (1000.0, True, True, True, 1.0, False),
        (1000.0, True, False, False, 1.0, True),  # no line to the old one
        (1000.0, True, False, True, 5.1, True),  # its last look is old
    ],
)
def test_a_fight_exchanges_its_enemy_as_the_game_does(  # noqa: PLR0917 - one line of the table
    away: float, old_fires: bool, new_fires: bool, line: bool, since: float, exchanges: bool
) -> None:
    obs: Any = SimpleNamespace(time=100.0, squared_distance=jnp.asarray([[away**2, 500.0**2]]))
    state = stock_state(1, 2)._replace(foe_line=jnp.asarray([line]), foe_at=jnp.asarray([100.0 - since]))
    fires = jnp.asarray([[old_fires, new_fires]])
    found = jaxstock._exchanges(obs, state, fires, jnp.asarray([0]), jnp.asarray([1]))
    assert bool(found[0]) == exchanges


def test_the_fight_stays_with_a_near_enemy_it_lost_while_another_one_is_in_view() -> None:
    bots = _Bots(_hold_map())
    bots.state = stock_state(3, 5)
    for step in range(16):
        bots.call(QUIET + step / 10, attacker=3, seen_by=(0,), second=(5, ()))
    # Both stay where they are, 1,000 and 3,000 units away. Only the far one is in view from here on.
    for step in range(16, 45):
        bots.call(QUIET + step / 10, attacker=3, second=(5, (0,)))
        assert (int(bots.state.primary[0]), int(bots.state.foe[0])) == (ATTACKER, ATTACKER)


def test_a_run_from_a_grenade_comes_before_the_fire_at_a_lost_enemys_place() -> None:
    # The enemy was last seen in area 4, which does not see the hiding spot in area 1.
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    for step in range(16):
        bots.call(QUIET + step / 10, attacker=4, seen_by=(0,), suppresses=480.0)
    # Its attack goes on for half a second after the loss.
    for step in range(16, 23):
        bots.call(QUIET + step / 10, attacker=4, suppresses=480.0)
    fires, goes = [], []
    for step in range(12):
        orders = bots.call(QUIET + 2.3 + step / 10, attacker=4, suppresses=480.0, danger=(True, 0.5))
        fires.append(not bool(jnp.isnan(orders.suppress_at[0, 0])))
        goes.append(int(orders.move_area[0]))
    # It fires until it has recognized the grenade.
    assert fires[0]
    assert (fires[-1], goes[-1]) == (False, 1)
    assert fires == [area != 1 for area in goes]


def test_a_run_from_a_grenade_comes_before_a_fight_with_the_knife() -> None:
    def goes(danger: tuple[bool, float]) -> int:
        bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
        for step in range(12):
            orders = bots.call(QUIET + step / 10, attacker=4, seen_by=(0,), knife=True, danger=danger)
        return int(orders.move_area[0])

    # With the knife in its hand a bot runs at the enemy it sees, unless a grenade lies near it.
    assert (goes((False, np.inf)), goes((True, 0.5))) == (4, 1)


def test_a_throw_comes_before_the_fire_at_a_lost_enemys_place() -> None:
    bots = _Bots(_hold_map(zone=(6,)), nav=(2, 1, 1), suppress_for=5.0)
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS, "suppresses": 480.0}
    for step in range(16):
        bots.call(QUIET + step / 10, seen_by=(0,), **call)
    # The third one named the place: a fight that fires or goes after its enemy names none itself.
    state = bots.state
    bots.state = _named(state, 2, 3, QUIET + 20.0)
    kinds, fires = [], []
    for step in range(60):
        orders = bots.call(QUIET + 1.6 + step / 10, **call)
        kinds.append(int(orders.throw_kind[0]))
        fires.append(not bool(jnp.isnan(orders.suppress_at[0, 0])))
    throw = kinds.index(FRAG)
    # From the decision in which it throws until the grenade has left its hand.
    left = throw + int(10 * jaxstock._throw_seconds()[FRAG])
    assert not any(fires[throw:left])
    without = _Bots(_hold_map(zone=(6,)), nav=(2, 1, 1), suppress_for=5.0)
    assert any(_suppresses(without, 1.5, 480.0)[throw:left])
    # The throw only holds the fire up.
    assert any(fires[left:])


def test_the_stock_bots_play_at_the_normal_difficulty_everywhere() -> None:
    reads = json.loads((Path(__file__).parents[1] / "fixtures" / "perception_reads.json").read_text())["values"]
    server = next(r["expected"] for r in reads if r["name"] == "owner_server_bot_difficulty")
    assert server == int(dict(BOT_SETTINGS)["ins_bot_difficulty"]) == 1
    # The policy has no value of another difficulty: it plays the settings without a factor.
    assert not [name for name in STOCK_CVARS.values() if re.search("easy|hard|impossible", name)]


def _named(state: StockState, by: int, area: int, until: float) -> StockState:
    """The state in which bot `by` named the middle of `area` as the place of its lost enemy."""
    return state._replace(
        named=state.named.at[by].set(area),
        named_at=state.named_at.at[by].set(jnp.asarray([CENTRES[area], 0.0, 0.0])),
        named_until=state.named_until.at[by].set(until),
    )


def _throws(bots: _Bots, start: float, seconds: float, **call: Any) -> list[tuple[float, int, int, int]]:
    """The time after `start`, the bot, the kind and the area of each throw in the `seconds` after `start`."""
    out = []
    for step in range(1, round(seconds * 10) + 1):
        orders = bots.call(start + step / 10, **call)
        out += [
            (step / 10, bot, int(kind), int(orders.throw_area[bot]))
            for bot, kind in enumerate(orders.throw_kind)
            if kind >= 0
        ]
    return out


def test_the_difficulty_of_the_server_scales_the_settings_that_the_game_scales() -> None:
    def owners(level: str, **cvars: str) -> dict[str, float]:
        server = server_settings.ServerSettings({"ins_bot_difficulty": level, **cvars}, {}, "", "", {})
        return {name: jaxstock._owners(name, server) for name in STOCK_CVARS}

    normal, hard = owners("1"), owners("2")
    scaled = {name: hard[name] / normal[name] for name in normal if hard[name] != normal[name]}
    assert scaled == pytest.approx(
        {
            "aim_near": 0.8,
            "aim_far": 0.8,
            "recognise": 0.8,
            "tracking": 0.85,
            "attack_delay": 0.8,
            "turn_calm": 1.1,
            "turn_middle": 1.1,
            "turn_high": 1.1,
            # The level itself (`ins_bot_difficulty`, 2 for hard against 1), a setting that the bots' rules read.
            "difficulty": 2.0,
        }
    )
    assert owners("0")["recognise"] == pytest.approx(2.0 * normal["recognise"])
    assert owners("3", bot_attackdelay_frac_difficulty_impossible="0.2")["attack_delay"] == pytest.approx(
        0.2 * normal["attack_delay"]
    )


def test_a_bot_with_an_almost_empty_gun_runs_to_a_hiding_spot_and_reloads_there() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}))
    fight: dict[str, Any] = {"attacker": 4, "seen_by": (0,)}
    t, orders = bots.begins(QUIET, **fight, rounds=3.0)
    # A teammate stands in area 3, so it advances.
    assert (int(orders.move_area[0]), bool(orders.reload[0])) == (4, False)
    orders = bots.call(t + 0.1, **fight, rounds=2.0)
    assert (int(orders.move_area[0]), float(orders.hurry_over[0]), bool(orders.reload[0])) == (1, 0.0, False)
    bots.nav[0] = 1
    orders = bots.call(QUIET + 5.0, **fight, rounds=2.0)
    assert (int(orders.move_area[0]), bool(orders.reload[0])) == (1, True)
    # It stays for the reload, and fights on with the full gun.
    orders = bots.call(QUIET + 5.1, **fight, rounds=2.0, reloading=True)
    assert (int(orders.move_area[0]), bool(orders.reload[0])) == (1, False)
    bots.nav[0] = 2
    assert int(bots.begins(QUIET + 8.0, **fight, rounds=30.0)[1].move_area[0]) == 4


@pytest.mark.parametrize(
    ("spots", "enemy", "goes"),
    [
        # Bot 1 stands in area 2, and each area is 1,000 units from the next. The nearest spot is its own.
        ({2: 1, 3: 1}, 4, 3),
        # A spot farther away than the enemy is none.
        ({2: 1, 4: 1}, 3, 2),
        # The nearest areas are listed until they hold more than 50 spots, and only the 20 farthest spots are tried.
        ({2: 1, 3: 50, 4: 1}, 4, 3),
        ({2: 1, 3: 49, 4: 1}, 4, 4),
        ({2: 1, 4: 19}, 3, 2),
        ({2: 1, 4: 20}, 3, None),
    ],
)
def test_cover_is_the_farthest_hiding_spot_that_is_no_farther_than_the_enemy(
    spots: dict[int, int], enemy: int, goes: int | None
) -> None:
    # Every area sees every other one: whether the enemy sees the spot does not count.
    bots = _Bots(_hold_map(zone=(5,), spots={area: (1,) * count for area, count in spots.items()}))
    bots.call(QUIET)
    _excited(bots, 9.0)
    for i in range(12):
        bots.call(QUIET + 0.1 + i / 10, attacker=enemy, seen_by=(0,))
    assert bool(bots.state.scared[0])
    assert bool(bots.state.runs_off[0]) == (goes is None)
    if goes is not None:
        assert int(bots.state.cover[0]) == goes


def _lane() -> SimMap:
    """Seven areas in a row, 200 units apart, without a hiding spot."""

    def lane_area(i: int) -> SimArea:
        x = 200.0 * i
        corners = ((x - 99, -40.0, 0.0), (x + 99, -40.0, 0.0), (x + 99, 40.0, 0.0), (x - 99, 40.0, 0.0))
        return SimArea(i, (x, 0.0, 0.0), 0, corners, None)

    areas = tuple(lane_area(i) for i in range(1, 8))
    ids = [a.id for a in areas]
    edges = tuple(SimEdge(s, t, 200.0, 200 / 220, "walk") for s in ids for t in (s - 1, s + 1) if t in ids)
    stages = (
        SimStage(
            0,
            SimObjective("capture_zone", (200.0, 0.0, 0.0), (1,)),
            SimZone("a", ATTACK, ((1400.0, 0.0, 0.0),), (7,)),
            SimZone("d", DEFEND, ((800.0, 0.0, 0.0),), (4,)),
        ),
    )
    sees = {i: [j for j in ids if j != i] for i in ids}
    return with_rays_like_nav(SimMap("lane", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


def test_without_a_hiding_spot_the_way_off_leads_to_the_outermost_areas_within_420_units() -> None:
    tables = stock_tables(_lane())
    assert tables.ids.tolist() == list(range(1, 8))
    # From area 4 the areas 2 and 6 are 400 units away, 1 and 7 are 600.
    assert {2, 6} <= set(tables.retreat[3].tolist()) <= {2, 3, 5, 6}


def test_a_scared_bot_without_a_hiding_spot_runs_from_its_enemy_and_fires_no_round() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    tables = stock_tables(_hold_map(zone=(5,)))
    # The areas of this map lie too far apart to run off to: from area 2 let it be 1 or 3.
    ways = tables.retreat.at[1].set(jnp.asarray([3, 1] * (tables.retreat.shape[1] // 2), jnp.int32))
    bots.fn = functools.partial(_defend, tables._replace(retreat=ways))
    bots.call(QUIET)
    _excited(bots, 10.0)
    calls = []
    for i in range(80):
        calls.append(bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,)))
        _excited(bots, 10.0)
    ran = [int(c.move_area[0]) for c in calls]
    first = ran.index(1)
    assert set(ran[first:]) == {1}, "away from the enemy in area 4, and again when the 5 s are over"
    assert not any(bool(c.fire[0]) for c in calls)
    assert all(int(c.aim_agent[0]) == -1 for c in calls[first:])
    # With an almost empty gun it runs the same way, and reloads after 5 s.
    bots = _Bots(_hold_map(zone=(5,)))
    bots.fn = functools.partial(_defend, tables._replace(retreat=ways))
    t, _ = bots.begins(QUIET, attacker=4, seen_by=(0,), rounds=30.0)
    calls = [bots.call(t + 0.1 + i / 10, attacker=4, seen_by=(0,), rounds=2.0) for i in range(52)]
    assert {int(c.move_area[0]) for c in calls[:49]} == {1}
    assert [bool(c.reload[0]) for c in calls].index(True) == 50


def _fear_of_the_next_life(ends: bool) -> list[float]:
    """The arousal of bot 1 in the 40 s after its respawn. It died in a fight, or (`ends`) after the end of one."""
    bots = _Bots(_hold_map(), arousal_combat=10.0)
    t, _ = bots.begins(QUIET, attacker=3, seen_by=(0,))
    assert bots.mode[0] == COMBAT
    if ends:
        for _ in range(400):
            t += 0.1
            bots.nav[0] = 3  # at the place where it lost them, so that it forgets them
            bots.call(t, attacker=6)
            if bots.mode[0] != COMBAT:
                break
        assert bots.mode[0] != COMBAT
    bots.call(t + 0.1, attacker=6, alive=(False, True, True), health=(0.0, 100.0, 100.0))
    bots.nav[0] = 2
    fear = []
    for step in range(41):
        bots.call(t + 1.0 + step, attacker=6, respawned=(0,) if step == 0 else ())
        fear.append(float(bots.state.arousal[0]))
    return fear


def test_a_bot_that_died_in_a_fight_is_in_combat_in_its_next_life_and_gets_scared_without_an_enemy() -> None:
    fear = _fear_of_the_next_life(ends=False)
    # It rises from 0, by a quarter each second.
    assert fear == [min(0.25 * i, 10.0) for i in range(1, 42)]
    assert fear.index(jaxstock.SCARED) == 31
    assert max(_fear_of_the_next_life(ends=True)) == 0.0


def _runs(danger: tuple[bool, float], *more: tuple[bool, float], **call: Any) -> list[int]:
    """Where bot 1, in area 2, goes in each decision of a second with a grenade at `danger`, then with it at each of
    `more`. The one hiding spot of the map is in area 1."""
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}))
    places = (danger, *more)
    return [
        int(bots.call(QUIET + (10 * i + step) / 10, danger=place, **call).move_area[0])
        for i, place in enumerate(places)
        for step in range(10)
    ]


def test_a_bot_runs_to_cover_from_a_grenade_it_catches_sight_of_within_its_radius() -> None:
    runs = _runs((True, 0.5))
    # It needs its time to recognize it, then it runs on.
    assert runs[0] != 1
    assert set(runs[2:]) == {1}
    # Not in view, or out of the radius.
    assert 1 not in _runs((False, 0.5))
    assert 1 not in _runs((True, 1.1))
    # In a fight too, though the enemy sees the spot.
    assert 1 in _runs((True, 0.5), attacker=6, seen_by=(0,))


def test_a_guard_that_crouches_at_its_post_stands_up_to_run_from_a_grenade() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}), nav=(2, 2, 2))
    bots.call(QUIET)
    post = {"mode": jnp.full(3, GUARD, jnp.int32), "area": jnp.full(3, 2, jnp.int32)}
    bots.state = bots.state._replace(**post, leave_at=jnp.full(3, 1e6, jnp.float32))
    bots.forget_places()
    assert int(bots.call(QUIET + 0.1).stance[0]) == STANCES.index("crouch")
    for step in range(10):
        orders = bots.call(QUIET + 0.2 + step / 10, danger=(True, 0.5))
    assert (int(orders.move_area[0]), int(orders.stance[0])) == (1, STANCES.index("stand"))


@pytest.mark.parametrize("mode", [GUARD, HOLD])
def test_a_bot_goes_back_to_its_post_after_it_ran_from_a_grenade(mode: int) -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}), nav=(2, 2, 2))
    bots.call(QUIET, attacker=4)
    post = {"mode": jnp.full(3, mode, jnp.int32), "area": jnp.full(3, 2, jnp.int32)}
    bots.state = bots.state._replace(**post, leave_at=jnp.full(3, 1e6, jnp.float32))
    # The attacker stands outside the point (area 6 lies within it), so nothing else calls the bot.
    goes = [int(bots.call(QUIET + 0.1 + step / 10, attacker=4, danger=(True, 0.5)).move_area[0]) for step in range(10)]
    assert goes[-1] == 1
    # It gets there, and the grenade is gone.
    bots.nav[0] = 1
    assert int(bots.call(QUIET + 3.0, attacker=4).move_area[0]) == 2
    assert bots.mode[0] == mode


def test_a_bot_walks_up_to_a_charge_that_it_saw_from_afar() -> None:
    assert 1 not in _runs((True, 1.5), (True, 0.5))
    # When it comes into view again it counts as new.
    assert _runs((True, 1.5), (False, 0.5), (True, 0.5))[-1] == 1


def _without_a_walk(bots: _Bots) -> None:
    bots.state = bots.state._replace(walk_to=jnp.full(3, -1, jnp.int32))


def _excited(bots: _Bots, level: float) -> None:
    bots.state = bots.state._replace(arousal=jnp.full(3, level, jnp.float32))


@pytest.mark.parametrize(("level", "goes"), [(7.9, 5), (8.0, 1)])
def test_a_walk_to_a_place_outlives_an_advance_but_not_a_retreat(level: float, goes: int) -> None:
    # An advance asks for its walk with a lower rank and ends no other, a retreat ends them all as it begins.
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.call(QUIET)
    bots.state = bots.state._replace(
        walk_to=jnp.full(3, 5, jnp.int32), walk_rank=jnp.full(3, jaxstock.WALK_LOOK, jnp.int8)
    )
    _excited(bots, level)
    calls = [bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,)) for i in range(20)]
    assert int(calls[0].move_area[0]) == 5
    assert [int(c.move_area[0]) for c in calls[5:]] == [goes] * 15
    assert bool(bots.state.attacks[0]) == (goes == 5)


@pytest.mark.parametrize(("level", "goes"), [(7.9, 4), (8.0, 1)])
def test_a_bot_that_is_too_aroused_to_attack_goes_to_cover_and_fires_on_the_way(level: float, goes: int) -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.call(QUIET)
    _without_a_walk(bots)
    _excited(bots, level)
    calls = [bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,)) for i in range(55)]
    # In the first calls it recognises them and thinks.
    assert [int(c.move_area[0]) for c in calls[5:]] == [goes] * 50
    assert bool(bots.state.scared[0]) == (goes == 1)
    assert bool(bots.state.attacks[0]) == (goes == 4)
    assert any(bool(c.fire[0]) for c in calls)
    assert all(int(c.aim_agent[0]) == ATTACKER for c in calls[20:])


def test_an_attack_under_way_goes_on_when_the_bot_gets_more_aroused() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    t, _ = bots.begins(QUIET, attacker=4, seen_by=(0,))
    _excited(bots, 10.0)
    assert int(bots.call(t + 0.1, attacker=4, seen_by=(0,)).move_area[0]) == 4
    # With the enemy out of sight the attack ends, and then the bot retreats.
    ends = [int(bots.call(t + 0.2 + i / 10, attacker=4).move_area[0]) for i in range(8)]
    assert ends[0] == 4
    assert ends[-1] == 1


def test_a_scared_bot_stays_in_cover_and_attacks_again_once_it_calmed_down() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.call(QUIET)
    _excited(bots, 9.0)
    # The fight decides once it recognised the enemy, and thought.
    for step in range(1, 8):
        bots.call(QUIET + step / 10, attacker=4, seen_by=(0,))
    bots.nav[0] = 1
    assert int(bots.call(QUIET + 0.8, attacker=4).move_area[0]) == 1
    _excited(bots, 5.0)
    bots.begins(QUIET + 0.9, attacker=4, seen_by=(0,))
    assert not bool(bots.state.scared[0])


@pytest.mark.parametrize(("level", "fires"), [(10.0, False), (5.0, True)])
def test_a_scared_bot_fires_no_round_in_its_cover(level: float, fires: bool) -> None:
    # The enemy sees no part of the area of the spot, but the bot sees them for a moment.
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.nav[0] = 1
    bots.call(QUIET)
    _excited(bots, level)
    calls = [bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,)) for i in range(50)]
    assert bool(bots.state.scared[0]) == (not fires)
    assert any(bool(c.fire[0]) for c in calls) == fires


def test_a_chase_under_way_goes_on_when_the_bot_gets_too_aroused() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.begins(QUIET, attacker=4, seen_by=(0,))
    bots.call(QUIET + 1.5, attacker=4, seen_by=(0,))
    lost = QUIET + 1.5 + CHASE_AFTER + 0.1
    assert int(bots.call(lost, attacker=4).move_area[0]) == 4
    _excited(bots, 10.0)
    assert int(bots.call(lost + 0.1, attacker=4).move_area[0]) == 4
    # The chase looks for its enemy once a second and ends with the sight of them. The fight asks about the arousal
    # again.
    for step in range(2, 14):
        orders = bots.call(lost + step / 10, attacker=4, seen_by=(0,))
    assert int(orders.move_area[0]) == 1
    assert bool(bots.state.scared[0])
    # One that was too aroused before the time of the chase stays in cover.
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    bots.call(QUIET)
    _excited(bots, 10.0)
    for step in range(1, 8):
        bots.call(QUIET + step / 10, attacker=4, seen_by=(0,))
    assert int(bots.call(lost + 0.2, attacker=4).move_area[0]) == 1


def test_a_scared_bot_decides_about_its_fire_only_when_it_asks_for_its_look() -> None:
    def decisions(level: float) -> list[float]:
        """The times at which a bot pressed its trigger, once its head was at rest."""
        bots, times, ends = _Bots(_hold_map(zone=(5,), spots={1: (1,)})), [], -np.inf
        bots.call(QUIET)
        _excited(bots, level)
        for i in range(60):
            bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,))
            if (end := float(bots.state.burst_end[0])) != ends and i > 30:
                times.append(i / 10)
            ends = end
        return times

    # A bot that attacks decides in each step, and one that is scared every 18 server ticks.
    assert np.diff(decisions(5.0)) == pytest.approx(0.1)
    scared = np.diff(decisions(10.0))
    assert set(scared.round(1)) == {0.2, 0.3}
    assert scared.mean() == pytest.approx(jaxstock.LOOK_ASKED, abs=0.02)


def _first_shot(level: float, gun: str) -> int:
    """The number of the first step in which a bot at arousal `level` fires at an enemy 2,000 units away."""
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}))
    bots.call(QUIET, attacks=gun)
    _excited(bots, level)
    fires = [bool(bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), attacks=gun).fire[0]) for i in range(60)]
    return fires.index(True)


def test_a_scared_bot_raises_its_sights_first_where_the_enemy_is_far_for_its_gun() -> None:
    # The enemy is farther away than half the longest range of a submachine gun, and nearer than half that of a rifle.
    longest = BOT_ATTACK_RANGES
    assert (
        jaxstock.SIGHTS_PART * longest["smg"][2] < 2000.0 < jaxstock.SIGHTS_PART * longest["rifle_controlled_fire"][2]
    )
    late = _first_shot(10.0, "smg") - _first_shot(10.0, "rifle_controlled_fire")
    assert 2 <= late <= 3
    # A bot that attacks has them up already. (With this gun it sprints at an enemy this far and fires no round. The
    # bots here never move, so an attack ends after `ATTACK_IDLE` seconds and the next one begins: look at the first.)
    _has_its_sights_up_from_the_start_of_its_attack("smg", round(10 * jaxstock.ATTACK_IDLE))


def _has_its_sights_up_from_the_start_of_its_attack(gun: str, steps: int) -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET, attacks=gun)
    _excited(bots, 5.0)
    down, attacks = [], []
    for i in range(steps):
        orders = bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), attacks=gun)
        down.append(bool(orders.hip[0]))
        attacks.append(bool(bots.state.attacks[0]))
    # The fight presses for them as it begins the attack; until then the bot recognises its enemy and thinks.
    begins = attacks.index(True)
    assert begins > 0
    assert all(attacks[begins:])
    assert down == [True] * begins + [False] * (steps - begins)


def test_a_scared_bot_has_its_sights_down_until_its_attack_delay_is_over() -> None:
    gun = "rifle_controlled_fire"
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}))
    bots.call(QUIET, attacks=gun)
    _excited(bots, 10.0)
    calls = [bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), attacks=gun) for i in range(60)]
    up = [not bool(c.hip[0]) for c in calls]
    # They go up with its first shot, which this gun does not hold back at this distance.
    assert up.index(True) == [bool(c.fire[0]) for c in calls].index(True) > 0


def test_a_bot_fires_at_nobody_who_spawned_less_than_ten_seconds_ago() -> None:
    fires = {}
    for spawns in (0, 1):
        bots = _Bots(_hold_map(zone=(5,)))
        bots.call(QUIET)
        calls = []
        for i in range(150):
            # The arousal stays the same, so the bot attacks all the time.
            _excited(bots, 5.0)
            calls.append(bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), spawns=spawns))
        fires[spawns] = [bool(c.fire[0]) for c in calls]
        # It turns to them all the same.
        assert int(calls[50].aim_agent[0]) == ATTACKER
    first = fires[0].index(True)
    assert first < 90
    # The spawn is noticed at the first of these calls.
    assert not any(fires[1][:100])
    assert any(fires[1][100:])


def test_a_bot_that_attacks_is_not_kept_from_its_sights() -> None:
    _has_its_sights_up_from_the_start_of_its_attack("rifle_controlled_fire", 30)


def test_the_attack_delay_starts_again_when_the_enemy_comes_back_into_view() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET)
    for i in range(5):
        bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), open_line=True)
    seen = float(bots.state.seen_for[0, ATTACKER])
    assert float(bots.state.since[0]) == pytest.approx(QUIET + 0.1)
    # The head stays on an enemy it loses for a moment.
    bots.call(QUIET + 0.6, attacker=4, open_line=True)
    assert int(bots.state.target[0]) == ATTACKER
    bots.call(QUIET + 0.7, attacker=4, seen_by=(0,), open_line=True)
    assert float(bots.state.since[0]) == pytest.approx(QUIET + 0.7)
    # The time of the aim error goes on from where it was.
    assert float(bots.state.seen_for[0, ATTACKER]) >= seen


def test_a_scared_bot_goes_to_cover_when_its_fight_decides_not_when_it_sees_the_enemy() -> None:
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}), recognise=0.65)
    bots.call(QUIET)
    _excited(bots, 10.0)
    scared = []
    for step in range(1, 15):
        bots.call(QUIET + step / 10, attacker=4, seen_by=(0,))
        scared.append(bool(bots.state.scared[0]))
        assert int(bots.state.chased[0]) == -1, "it asks about its fear before a chase"
    # It takes 0.65 s times a factor of its arousal of 1.3 to recognise them, and a think or two.
    assert 8 <= scared.index(True) <= 11


def test_a_scared_bot_that_can_go_nowhere_stands_and_fires_no_round() -> None:
    # No hiding spot, and no other area within reach of a run away from the enemy.
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET)
    _excited(bots, 10.0)
    calls = [bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,)) for i in range(50)]
    assert bool(bots.state.scared[0])
    # The retreat ends the walk it was on.
    assert {int(c.move_area[0]) for c in calls[10:]} == {2}
    assert not any(bool(c.fire[0]) for c in calls)


@pytest.mark.parametrize(("level", "fires"), [(10.0, False), (0.0, True)])
def test_a_scared_bot_that_can_go_nowhere_does_not_fire_at_the_place_of_its_lost_enemy(
    level: float, fires: bool
) -> None:
    bots = _Bots(_hold_map(zone=(5,)), suppress_for=5.0)
    bots.call(QUIET)
    _excited(bots, level)
    for i in range(20):
        bots.call(QUIET + 0.1 + i / 10, attacker=4, seen_by=(0,), suppresses=480.0)
    lost = [bots.call(QUIET + 2.1 + i / 10, attacker=4, suppresses=480.0).suppress_at[0, 0] for i in range(20)]
    assert bool(bots.state.scared[0]) == (not fires)
    assert (not np.isnan(lost).all()) == fires


def test_a_bot_reloads_where_it_is_without_cover_or_after_15_seconds_on_the_way() -> None:
    fight: dict[str, Any] = {"attacker": 4, "seen_by": (0,), "rounds": 2.0}
    orders = _Bots(_hold_map(zone=(5,))).call(QUIET, **fight)
    assert (int(orders.move_area[0]), bool(orders.reload[0])) == (2, True)
    bots = _Bots(_hold_map(zone=(5,), spots={1: (1,)}, hidden=(1, 4)))
    assert [bool(bots.call(QUIET + t, **fight).reload[0]) for t in (0.0, 14.9, 15.0)] == [False, False, True]


FRAGS = (1, 0, 0, 0)


def _late(sim: SimMap, nav: tuple[int, ...] = (2, 1, 1), throw: Any = None) -> _Bots:
    """Bots that begin a fight some 2 s after they saw an enemy for a moment. There is no line to them by then, so the
    fight waits before it goes after them, and names their place for a grenade."""
    return _Bots(sim, nav=nav, throw=throw, recognise=2.0)


@pytest.mark.parametrize(
    ("nav", "attacker", "bot"),
    [
        # Bot 0 is 1,000 units from the lost enemy, the most that a place of 100 units radius may be away.
        ((2, 1, 1), 3, 0),
        # Bot 1 is nearer, never saw the enemy and has nobody to fight, but the third stands beside the place.
        ((2, 3, 3), 3, None),
        # Too far for everyone.
        ((1, 1, 1), 3, None),
    ],
)
def test_a_bot_throws_a_grenade_where_its_team_lost_an_enemy(
    nav: tuple[int, ...], attacker: int, bot: int | None
) -> None:
    bots = _late(_hold_map(zone=(6,)), nav)
    bots.call(QUIET, attacker=attacker, seen_by=(0,), grenades=FRAGS)
    thrown = _throws(bots, QUIET, 4.9, attacker=attacker, grenades=FRAGS)
    assert [t[1:] for t in thrown] == ([] if bot is None else [(bot, FRAG, attacker)])
    # The place is named 3 s after the enemy was lost, and a bot looks for one each second.
    assert all(3.0 <= t[0] <= 4.0 for t in thrown)


def test_a_bot_from_which_no_throw_lands_leaves_the_place_to_another() -> None:
    sim = _hold_map(zone=(6,))
    row = {area.id: i for i, area in enumerate(sim.areas)}
    lands = np.ones((len(row), len(row)), np.bool_)
    lands[row[2], row[3]] = False
    for nav, throwers in (((2, 1, 1), []), ((2, 2, 4), [2])):
        bots = _late(sim, nav, np.packbits(lands, axis=1))
        bots.call(QUIET, attacker=3, seen_by=(0,), grenades=FRAGS)
        thrown = _throws(bots, QUIET, 4.9, attacker=3, grenades=FRAGS)
        assert [(t[1], t[3]) for t in thrown] == [(bot, 3) for bot in throwers]
        # A place at which nobody threw stays free, and nobody stands still for it.
        assert np.asarray(bots.state.thrown).any() == bool(throwers)
        assert np.isneginf(np.asarray(bots.state.throw_at)[0])


@pytest.mark.parametrize(
    ("place", "aims", "throws"),
    [(3, False, True), (3, True, False), (2, False, False)],
    ids=["far away and turned away", "aims at the bot", "too near"],
)
def test_a_bot_throws_with_an_enemy_in_view_that_is_far_and_does_not_aim_at_it(
    place: int, aims: bool, throws: bool
) -> None:
    # The team throws at the point in a counterattack while bot 0 sees an enemy, and only bot 0 can throw.
    bots = _Bots(_hold_map(zone=(1,)), nav=(2, 2, 2))
    line = CENTRES[2] - CENTRES[place]
    facing = float(np.arctan2(0.0, line if aims else -line))
    call: dict[str, Any] = {"counterattack": True, "grenades": (3, 0, 0, 0), "facing": facing}
    assert bool(_throws(bots, QUIET, 4.0, attacker=place, seen_by=(0, 1, 2), **call)) == throws


@pytest.mark.parametrize(("fights", "every"), [(True, 1.0), (False, 4.0)])
def test_a_bot_looks_for_a_throw_each_second_in_a_fight_and_every_4_s_out_of_one(fights: bool, every: float) -> None:
    bots = _Bots(_hold_map(zone=(6,)))
    call: dict[str, Any] = {"attacker": 3, "seen_by": (0,)} if fights else {}
    looks = []
    for step in range(1, 100):
        bots.call(QUIET + step / 10, grenades=(0, 0, 0, 0), **call)
        looks.append(float(bots.state.think_at[0]))
    steps = np.diff(np.unique(looks))[1:]
    assert len(steps)
    np.testing.assert_allclose(steps, every, atol=0.11)


def test_the_head_turns_to_the_place_of_a_throw_ten_times_as_fast() -> None:
    bots = _late(_hold_map(zone=(6,)))
    bots.call(QUIET, attacker=3, seen_by=(0,), grenades=FRAGS)
    rates = []
    for step in range(1, 50):
        orders = bots.call(QUIET + step / 10, attacker=3, grenades=FRAGS)
        rates.append(float(orders.turn_rate[0]))
        if orders.throw_kind[0] >= 0:
            break
    assert rates[-1] == pytest.approx(jaxstock.ACTION_TURN * rates[-2])
    after = bots.call(QUIET + step / 10 + 0.1, attacker=3, grenades=FRAGS)
    assert float(after.turn_rate[0]) == pytest.approx(rates[-2])
    for look in (orders.look[0], after.look[0]):
        assert look[0] == 1.0
        assert float(look[1]) == pytest.approx(CENTRES[3])


def test_a_bot_that_throws_stands_still_and_holds_its_fire_and_no_other_bot_throws_at_that_place() -> None:
    bots = _late(_hold_map(zone=(6,)))
    bots.call(QUIET, attacker=3, seen_by=(0,), grenades=(5, 0, 0, 0))
    start = _throws(bots, QUIET, 4.0, attacker=3, grenades=(5, 0, 0, 0))[0][0]
    after = [bots.call(QUIET + start + t, attacker=3, seen_by=(0,), grenades=(5, 0, 0, 0)) for t in (0.3, 0.8)]
    assert [int(o.move_area[0]) for o in after] == [2, 2]
    assert not any(bool(o.fire[0]) for o in after)
    assert _throws(bots, QUIET + start + 2.0, 5.0, attacker=3, grenades=(5, 0, 0, 0)) == []


def test_a_bot_that_throws_goes_on_with_its_walk_and_one_that_reloads_without_cover_stops_where_it_stands() -> None:
    bots = _late(_hold_map(zone=(6,)))
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS, "halt": -1}
    bots.call(QUIET, **call, seen_by=(0,))
    walk = 5
    bots.state = bots.state._replace(
        walk_to=jnp.full(3, walk, jnp.int32), walk_rank=jnp.full(3, jaxstock.WALK_LOOK, jnp.int8)
    )
    start = _throws(bots, QUIET, 4.0, **call)[0][0]
    assert int(bots.state.walk_to[0]) == walk
    assert int(bots.call(QUIET + start + 0.5, **call).move_area[0]) == walk
    # With an area as its goal a walking bot would go on to the middle of that area.
    orders = _Bots(_hold_map(zone=(5,))).call(QUIET, attacker=4, seen_by=(0,), rounds=2.0, halt=-1)
    assert (int(orders.move_area[0]), bool(orders.reload[0])) == (-1, True)


def test_a_bot_that_a_flash_stops_goes_on_with_its_walk_and_stands_without_one() -> None:
    walks = _Bots(_hold_map(zone=(5,)))
    walks.call(QUIET, halt=-1)
    for walk_to, goes in ((4, 4), (-1, -1)):
        walks.state = walks.state._replace(walk_to=jnp.full(3, walk_to, jnp.int32))
        assert int(walks.call(QUIET + 0.1, flashed=(0,), halt=-1).move_area[0]) == goes


def test_a_bot_that_left_the_fight_to_reload_throws_and_reloads_only_when_the_grenade_has_left() -> None:
    bots = _late(_hold_map(zone=(6,)))
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS, "rounds": 2.0}
    bots.call(QUIET, seen_by=(0,), **call)
    # The third one named the place, and only the first is near enough to throw at it.
    state = bots.state
    bots.state = _named(state, 2, 3, QUIET + 20.0)
    kinds, reloads, retreats = [], [], []
    for step in range(1, 60):
        retreats.append(bool(jnp.isfinite(bots.state.cover_until[0])))
        orders = bots.call(QUIET + step / 10, **call)
        kinds.append(int(orders.throw_kind[0]))
        reloads.append(bool(orders.reload[0]))
    throw = kinds.index(FRAG)
    assert retreats[throw]
    left = throw + int(10 * jaxstock._throw_seconds()[FRAG])
    assert not any(reloads[throw:left])
    assert any(reloads[left:])


def test_a_throw_ends_when_a_stock_bot_lets_go_of_that_kind_of_grenade() -> None:
    seconds = jaxstock._throw_seconds()
    assert all(0.85 <= seconds[kind] < 2.2 for kind in (FRAG, SMOKE, FLASH, jaxstock.FIRE, jaxstock.INCENDIARY))
    assert len(set(seconds)) > 2


@pytest.mark.parametrize(
    ("held", "bots_at", "kind", "places"),
    [((3, 3, 0, 0), 3, SMOKE, {2, 4}), ((3, 3, 0, 0), 2, FRAG, {3}), ((0, 0, 0, 3), 2, FLASH, set())],
    ids=["smoke goes around the point", "a frag goes into the point", "a flash goes nowhere"],
)
def test_in_a_counterattack_the_bots_throw_around_the_point_and_into_it(
    held: tuple[int, ...], bots_at: int, kind: int, places: set[int]
) -> None:
    # The point is area 3. No bot throws at the area that it and the others stand in.
    sim, nav = _hold_map(zone=(3,)), (bots_at,) * 3
    bots = _Bots(sim, nav=nav)
    thrown = _throws(bots, QUIET, 45.0, counterattack=True, grenades=held)
    lethal = [t for t in thrown if t[2] != SMOKE]
    if kind == SMOKE:
        assert not lethal
        assert {t[3] for t in thrown} <= places
        assert thrown
    else:
        assert {(t[2], t[3]) for t in lethal} == {(kind, place) for place in places}
        # The point is named every 40 s, and one bot throws at it.
        assert len(lethal) == 2 * len(places)
        assert not lethal or lethal[1][0] - lethal[0][0] > 34.0
    assert _throws(_Bots(sim, nav=nav), QUIET, 5.0, grenades=held) == []


def _walls(*boxes: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]) -> tuple[Any, ...]:
    """The field of the corridor (`sightfield.solid_grid_of`): its floor, and the `boxes` (x, y and z from and to)."""
    cell, low = 8.0, np.array([-304.0, -304.0, -64.0])
    solid = np.zeros((450, 77, 32), np.uint32)
    x, y = (low[i] + cell * np.arange(solid.shape[i]) for i in range(2))
    z = low[2] + sightfield.RISE * np.arange(32 * 32)
    for bx, by, bz in (((-1e6, 1e6), (-1e6, 1e6), (-16.0, 0.0)), *boxes):
        levels = (z >= bz[0]) & (z < bz[1])
        words = (
            (levels.reshape(32, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32)
        )
        inside = ((x >= bx[0]) & (x <= bx[1]))[:, None] & ((y >= by[0]) & (y <= by[1]))[None]
        solid[inside] |= words
    return jnp.asarray(solid), jnp.asarray([*low, cell], jnp.float32)


# A roof over a place at 800 units, low enough to stop every high arc, and the front of the same shed.
_ROOF = ((630.0, 940.0), (-304.0, 304.0), (150.0, 170.0))
_FRONT = ((630.0, 640.0), (-304.0, 304.0), (0.0, 170.0))
# A small shed over the middle, closed to the front.
_SHED = (((740.0, 840.0), (-60.0, 60.0), (100.0, 120.0)), ((740.0, 750.0), (-60.0, 60.0), (0.0, 120.0)))


@pytest.mark.parametrize(
    ("boxes", "mate", "reach", "seconds", "point"),
    [
        ((), None, True, (0.8, 1.0), (800.0, 0.0)),
        # A wall that only the high arc clears.
        ((((400.0, 420.0), (-304.0, 304.0), (0.0, 300.0)),), None, True, (2.5, 3.0), (800.0, 0.0)),
        # A crate over the middle ends every direction.
        ((((750.0, 850.0), (-20.0, 20.0), (0.0, 400.0)),), None, False, None, None),
        # Behind the shed, at the whole radius in the first direction.
        (_SHED, None, True, (2.5, 3.3), (900.0, 0.0)),
        ((_ROOF, _FRONT), None, False, None, None),
        # A teammate in the line of the low arc: the high one goes over them. Under a roof a farther one does.
        ((), 700.0, True, (2.5, 3.0), (800.0, 0.0)),
        ((_ROOF,), None, True, (0.8, 1.0), (800.0, 0.0)),
        ((_ROOF,), 700.0, True, (0.8, 1.0), (900.0, 0.0)),
    ],
    ids=["open", "over a wall", "in a crate", "behind a shed", "in a shed", "over a mate", "a roof", "past a mate"],
)
def test_a_throw_goes_by_an_arc_that_no_wall_and_no_player_stops(
    boxes: Any, mate: float | None, reach: bool, seconds: Any, point: Any
) -> None:
    feet = jnp.asarray([[mate or 0.0, 0.0, 0.0]], jnp.float32)
    found, at, flies = jax.jit(jaxstock.toss)(
        _walls(*boxes),
        jnp.asarray([0.0, 0.0, 64.0]),
        jnp.asarray([800.0, 0.0, 0.0]),
        jnp.float32(100.0),
        jnp.asarray([mate is not None]),
        feet,
        jnp.asarray([72.0]),
    )
    assert bool(found) == reach
    if seconds is not None:
        assert seconds[0] < float(flies) < seconds[1]
    if point is not None:
        np.testing.assert_allclose(np.asarray(at)[:2], point, atol=jaxstock.TOSS_NEAR)
        assert -4.0 < float(at[2]) < 40.0


def test_a_bot_throws_at_the_point_itself_and_leaves_out_a_place_that_it_cannot_reach() -> None:
    # The place of the lost enemy is 30 units beside the middle of its area; the table of the areas has no throw there.
    sim = _hold_map(zone=(6,))
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS, "moved": -30.0}
    shut = (((1600.0, 1610.0), (-304.0, 304.0), (0.0, 4000.0)),)
    for boxes, throws in (((), 1), (shut, 0)):
        bots = _late(sim, throw=np.zeros((len(sim.areas), 1), np.uint8))
        walls = _walls(*boxes)
        bots.call(QUIET, seen_by=(0,), walls=walls, **call)
        thrown = []
        for step in range(1, 50):
            orders = bots.call(QUIET + step / 10, walls=walls, **call)
            thrown += [np.asarray(orders.throw_at[p]) for p in range(3) if orders.throw_kind[p] >= 0]
        assert len(thrown) == throws
        # A look that found nothing is over: no bot is left in it.
        assert not throws or np.linalg.norm(thrown[0][:2] - [1970.0, 0.0]) < jaxstock.TOSS_NEAR
        assert not throws or 0.5 < thrown[0][3] < 4.0


def test_a_bot_that_leaves_its_firing_position_to_reload_names_the_place_of_its_enemy() -> None:
    for fight, names in ((jaxstock.FROM_COVER, True), (jaxstock.PLACE, False)):
        bots = _Bots(_hold_map(zone=(6,)), nav=(2, 1, 1))
        call: dict[str, Any] = {"attacker": 3, "seen_by": (0,), "grenades": FRAGS}
        now, _ = bots.begins(QUIET, rounds=30.0, **call)
        low = bots.state.fight_low.at[0].set(now)
        bots.state = bots.state._replace(fight=bots.state.fight.at[0].set(fight), fight_low=low)
        bots.call(now + 0.1, rounds=2.0, **call)
        assert (int(bots.state.named[0]) == 3) == names


def test_the_place_of_a_lost_enemy_who_sprints_is_not_named() -> None:
    call: dict[str, Any] = {"attacker": 3, "grenades": FRAGS}
    for sprints, throws in ((True, 0), (False, 1)):
        bots = _late(_hold_map(zone=(6,)))
        bots.call(QUIET, seen_by=(0,), **call)
        assert len(_throws(bots, QUIET, 4.9, sprints=sprints, **call)) == throws


@pytest.mark.parametrize(
    ("before", "kinds"), [(None, set()), (1.0, {SMOKE}), (5.0, {FRAG}), (12.0, set())], ids=["alone", "1", "5", "12"]
)
def test_a_bot_that_dies_where_another_died_names_the_place_of_its_killer(
    before: float | None, kinds: set[int]
) -> None:
    # Bots 1 and 2 stand in one area, 1,000 units from the enemy whom nobody sees.
    bots = _Bots(_hold_map(zone=(6,)), nav=(2, 2, 2))
    call: dict[str, Any] = {"attacker": 3, "grenades": (3, 3, 0, 0)}
    bots.call(QUIET, **call)
    start = QUIET + 0.1
    if before is not None:
        bots.call(start, alive=(True, True, False), killed=(2,), **call)
        start += before
    # Whoever died is no teammate in the way; the first of the dead stays dead.
    dead: dict[str, Any] = {"alive": (True, False, before is None), "killed": (1,) if before is None else (1, 2)}
    thrown = _throws(bots, start, 5.0, **dead, **call)
    assert {t[2] for t in thrown} == kinds
    assert {t[3] for t in thrown} <= {3}


def test_a_bot_that_runs_from_a_grenade_leaves_the_place_to_throw_at_for_later() -> None:
    bots = _Bots(_hold_map(zone=(1,), spots={1: (1,)}), nav=(2, 2, 2))
    call: dict[str, Any] = {"counterattack": True, "grenades": (3, 3, 0, 0)}
    bots.call(QUIET, **call, danger=(True, 0.5))
    # Only the bot that runs looks for a place, a second after the start.
    bots.state = bots.state._replace(think_at=jnp.asarray([QUIET + 1.0, 1e9, 1e9], jnp.float32))
    assert _throws(bots, QUIET, 3.0, **call, danger=(True, 0.5)) == []
    assert (np.asarray(bots.state.named) >= 0).any()
    assert not np.asarray(bots.state.thrown).any()


def test_a_bot_forgets_an_enemy_after_30_seconds_without_news() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=5, seen_by=(0,))
    bots.call(QUIET + 2.0, attacker=5, seen_by=(0,))
    assert float(bots.state.seen_for[0, ATTACKER]) == pytest.approx(2.0)
    bots.call(QUIET + 2.0 + FORGET, attacker=5)
    assert bots.mode[0] == COMBAT
    assert float(bots.state.seen_for[0, ATTACKER]) == pytest.approx(2.0)
    bots.call(QUIET + 2.1 + FORGET, attacker=5)
    assert bots.mode[0] != COMBAT
    assert float(bots.state.seen_for[0, ATTACKER]) == 0.0


def test_no_bot_learns_of_an_enemy_from_a_teammate_that_sees_them() -> None:
    # Bots 2 and 3 are 1,000 and 2,000 units from the one that sees the enemy, and it sees both.
    bots = _Bots(_hold_map(hidden=(2, 5)))
    for step in range(120):
        bots.call(QUIET + step / 10, attacker=5, seen_by=(0,), mates=True)
    assert np.isfinite(np.asarray(bots.state.known_at[:, ATTACKER])).tolist() == [True, False, False]


def _knows(bots: _Bots, p: int = 0) -> bool:
    return bool(np.isfinite(np.asarray(bots.state.known_at[p, ATTACKER])))


@pytest.mark.parametrize(("knew", "fires", "news"), [(True, False, True), (False, False, False), (True, True, False)])
def test_the_steps_of_an_enemy_are_news_for_a_bot_that_knows_one_and_does_not_fire(
    knew: bool, fires: bool, news: bool
) -> None:
    bots = _Bots(_hold_map(hidden=(2, 5)))
    bots.call(QUIET, attacker=2, moved=100.0)
    if knew:
        bots.state = bots.state._replace(known_at=bots.state.known_at.at[0, ATTACKER].set(QUIET - 9.0))
    if fires:
        bots.own_shot = QUIET + 1.0
    bots.call(QUIET + 1.0, attacker=2, moved=420.0)
    assert (float(bots.state.known_at[0, ATTACKER]) == pytest.approx(QUIET + 1.0)) == news


@pytest.mark.parametrize(("hidden", "news"), [((2, 4), False), ((2, 6), True)])
def test_a_shot_is_news_where_the_areas_could_see_each_other(hidden: tuple[int, int], news: bool) -> None:
    bots = _Bots(_hold_map(hidden=hidden))
    bots.call(QUIET, attacker=4)
    bots.call(QUIET + 0.1, attacker=4, fires_at=3)
    assert _knows(bots) == news


def test_a_hit_is_news_from_any_distance() -> None:
    bots = _Bots(_hold_map(hidden=(2, 4)))
    bots.call(QUIET, attacker=4)
    # No sound of the shot reaches the bot.
    bots.call(QUIET + 0.1, attacker=4, fires_at=1, gun=0.0, health=(60.0, 100.0, 100.0))
    assert CENTRES[4] - CENTRES[2] > jaxstock.HIT_RANGE
    assert _knows(bots)


def _lured(**shot: Any) -> float:
    """The share of 40 seeds in which bot 1 goes to look at a shot from area 1, 1,000 units away."""
    found = 0
    for seed in range(40):
        bots = _Bots(_hold_map(zone=(5,), apart=1), seed)
        bots.call(QUIET, attacker=1)
        orders = bots.call(QUIET + 0.1, attacker=1, fires_at=3, **shot)
        found += int(orders.move_area[0]) == 1
        assert int(orders.move_area[1]) != 1  # 2,000 units away: too far to go and look
    return found / 40


def test_two_thirds_of_the_bots_near_a_shot_go_and_look() -> None:
    assert 0.5 < _lured() < 0.85


def _going(shots: int, attacker: int, **shot: Any) -> float:
    """The share of 60 seeds in which bot 1, in area 2, goes to look within `shots` decisions with a shot from area
    `attacker`."""
    found = 0
    for seed in range(60):
        bots = _Bots(_hold_map(zone=(5,), apart=attacker), seed)
        bots.call(QUIET, attacker=attacker)
        areas = [
            int(bots.call(QUIET + 0.1 * n, attacker=attacker, fires_at=3, **shot).move_area[0])
            for n in range(1, shots + 1)
        ]
        found += attacker in areas
    return found / 60


def test_every_shot_of_a_burst_draws_again() -> None:
    # 1 - 0.33 ** 4 = 0.99
    assert _going(4, 1) > 0.9


def test_a_shooter_in_view_or_with_a_clear_line_draws_more_bots_and_from_farther_away() -> None:
    # Area 4 is 2,000 units away.
    assert _going(1, 4) == 0.0
    assert 0.6 < _going(1, 4, open_line=True) < 0.9
    # 1 - 0.1 * 0.25 = 0.975
    assert _going(1, 4, open_line=True, ahead=True) > 0.9


def test_only_the_first_bot_in_range_hears_a_walker() -> None:
    # Bots 1 and 2 stand in the area through which an attacker runs.
    bots = _Bots(_hold_map(zone=(5,)), nav=(2, 2, 4))
    bots.call(QUIET, attacker=2, moved=100.0)
    first = bots.call(QUIET + 1.0, attacker=2, moved=420.0, open_line=True)
    assert [bool(on) for on in first.look[:, 0] > 0.0] == [True, False, False]
    # A dead bot does not take the sound from the next one.
    bots = _Bots(_hold_map(zone=(5,)), nav=(2, 2, 4))
    down = (False, True, True)
    bots.call(QUIET, attacker=2, moved=100.0, alive=down)
    second = bots.call(QUIET + 1.0, attacker=2, moved=420.0, open_line=True, alive=down)
    assert [bool(on) for on in second.look[:, 0] > 0.0] == [False, True, False]


def _looks(orders: Any) -> float | None:
    """Where on the line of areas bot 1 turns its head, or None."""
    return float(orders.look[0, 1]) if orders.look[0, 0] > 0.0 else None


def _turned_away(bots: _Bots, orders: Any, area: int | None = None) -> bool:
    """Whether bot 1 is told to look at the point that the game takes for a bot before a wall, from `area` or from the
    one it is in."""
    if not orders.look[0, 0] > 0.0:
        return False
    yaw = np.radians(337.5)
    here = np.array([CENTRES[bots.nav[0] if area is None else area], 0.0, 0.0])
    point = np.add(here, [1000 * np.cos(yaw), 1000 * np.sin(yaw), 38.0])
    return bool(np.allclose(orders.look[0, 1:], point, atol=0.01))


def _checks(seconds: float = 25.0, **call: Any) -> list[float]:
    """When bot 1, which does not move, is told to turn away from a wall."""
    bots = _Bots(_hold_map(zone=(5,)))
    steps = range(round(10 * seconds))
    return [round(0.1 * n, 1) for n in steps if _turned_away(bots, bots.call(QUIET + 0.1 * n, **call))]


def test_a_bot_that_stands_before_a_wall_turns_away_from_it_every_10_seconds() -> None:
    looked = _checks(walled=True, view=(0.0, 0.0))
    # It has stood for more than 2 s, and the look lasts 1 s. The next check comes 10 s after the first.
    starts = [t for t, before in zip(looked, [-1.0, *looked[:-1]], strict=True) if t - before > 0.5]
    assert len(starts) == 3
    assert starts[0] == pytest.approx(2.1, abs=0.11)
    assert np.diff(starts) == pytest.approx([10.1, 10.1], abs=0.11)
    assert len(looked) == pytest.approx(30, abs=2)


@pytest.mark.parametrize(
    ("walled", "pitch", "turns"), [(False, 0.0, False), (False, 14.0, False), (False, 15.0, True), (False, -15.0, True)]
)
def test_a_view_that_rises_or_falls_steeply_counts_as_one_at_a_wall(walled: bool, pitch: float, turns: bool) -> None:
    assert bool(_checks(4.0, walled=walled, view=(0.0, pitch))) == turns


def test_a_bot_that_walks_or_sees_an_enemy_does_not_turn_away_from_a_wall() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    for n in range(60):
        bots.nav[0] = 2 + n % 2
        assert not _turned_away(bots, bots.call(QUIET + 0.1 * n, walled=True, view=(0.0, 0.0)))
    assert not _checks(6.0, walled=True, view=(0.0, 0.0), seen_by=(0,))


def test_a_bot_that_is_hit_as_it_asks_turns_to_who_hit_it_and_not_away_from_the_wall() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    for n in range(21):
        bots.call(QUIET + 0.1 * n, attacker=7, walled=True, view=(0.0, 0.0))
    # It asks 2.1 s after it began to stand, and the attacker at 500 units hits it in that step.
    hit = bots.call(QUIET + 2.1, attacker=7, walled=True, view=(0.0, 0.0), fires_at=1, health=(60.0, 100.0, 100.0))
    assert _looks(hit) == 500.0


def test_a_bot_with_its_rocket_launcher_up_does_not_turn_away_from_a_wall() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET, walled=True, view=(0.0, 0.0))
    looked = []
    for n in range(1, 40):
        bots.state = bots.state._replace(rocket_busy=jnp.full(3, jnp.inf, jnp.float32))
        looked.append(_turned_away(bots, bots.call(QUIET + 0.1 * n, walled=True, view=(0.0, 0.0))))
    assert not any(looked)


def test_a_reload_that_begins_looks_for_a_wall_at_once() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    looked = []
    for n in range(30):
        bots.nav[0] = 2 + n % 2
        orders = bots.call(QUIET + 0.1 * n, walled=True, view=(0.0, 0.0), rounds=10.0, reloading=n >= 5)
        # The point stays where the bot stood when it asked: in area 3.
        looked.append(_turned_away(bots, orders, area=3))
    # One look of a second, although the bot walks, and none for the reload that goes on.
    assert looked.index(True) == 5
    assert sum(looked) == pytest.approx(10, abs=1)


def test_a_wall_close_ahead_of_the_eye_is_found_and_one_farther_away_or_behind_is_not() -> None:
    # Boxes of 4 units: a wall across x = 40, and floors and nothing else.
    solid = np.zeros((40, 20, 2), np.uint32)
    solid[20] = 0xFFFFFFFF
    grid = (jnp.asarray(solid), jnp.asarray([-40.0, -40.0, 0.0, 4.0], jnp.float32))
    eyes = jnp.asarray([[0.0, 0.0, 64.0], [0.0, 0.0, 64.0], [-44.0, 0.0, 64.0], [0.0, 0.0, 64.0]], jnp.float32)
    views = jnp.asarray([[0.0, 0.0], [180.0, 0.0], [0.0, 0.0], [90.0, 0.0]], jnp.float32)
    assert walled_ahead(grid, eyes, views, VIEW_AHEAD).tolist() == [True, False, False, False]
    # The ray reaches as far as the game's: a wall 72 units ahead is found, one 80 units ahead is not.
    far = jnp.asarray([[-32.0, 0.0, 64.0], [-40.0, 0.0, 64.0]], jnp.float32)
    assert walled_ahead(grid, far, views[jnp.asarray([0, 0])], VIEW_AHEAD).tolist() == [True, False]
    # A batch asks for its players, at their eyes and along their views.
    batch: Any = SimpleNamespace(_sight_grid=grid, _eyes=lambda core: eyes)
    players = jnp.asarray([2, 0])
    assert JaxPolicies._view_walled(batch, {"view": views}, players).tolist() == [False, True]


def test_a_bot_keeps_its_head_on_an_enemy_it_lost_for_half_a_second_and_then_lets_go() -> None:
    # Bot 1 stands at 1,000 units and the attacker at 800, then at 850 out of its sight. The line is clear for
    # as long as the attack runs, and closed after that: with a clear line the fight would turn the bot back.
    bots = _Bots(_hold_map(zone=(5,)))
    bots.begins(QUIET, attacker=7, moved=300.0, seen_by=(0,))
    # One that it has known for less than a second it would go after at once.
    last = QUIET + 1.5
    bots.call(last, attacker=7, moved=300.0, seen_by=(0,))
    lost = [bots.call(last + 0.1 * n, attacker=7, moved=350.0, open_line=n < 5) for n in range(1, 41)]
    # Its attack, which lasts half a second more, aims at them. Nothing turns it back after that, however near they are.
    assert [int(o.aim_agent[0]) for o in lost[:4]] == [ATTACKER] * 4
    assert [int(o.aim_agent[0]) for o in lost[10:]] == [-1] * 30
    assert [_looks(o) for o in lost[10:]] == [None] * 30


def test_the_fight_turns_the_head_to_an_enemy_out_of_view_and_a_chase_does_not() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET)
    for i in range(1, 21):
        bots.call(QUIET + 0.1 * i, attacker=7, seen_by=(0,), open_line=True)
    # From here on it does not see them, and no wall is between.
    rows = []
    for i in range(21, 171):
        time = QUIET + 0.1 * i
        before = bots.state
        bots.call(time, attacker=7, open_line=True)
        after = bots.state
        chases = int(before.chased[0]) >= 0 and int(after.chased[0]) >= 0
        rows.append((chases, bool(after.turn_until[0] > time), before, after))
    turned = [n for n, (_, turns, _, _) in enumerate(rows) if turns]
    chasing = [n for n, (chases, *_) in enumerate(rows) if chases]
    assert turned
    assert chasing
    # A chase asks for no look. One that the fight asked for just before it still runs to its end.
    for _, _, before, after in (rows[n] for n in chasing):
        assert float(after.turn_until[0]) == float(before.turn_until[0])
    began = chasing[0]
    assert not any(turns for _, turns, _, _ in rows[began + round(jaxstock.FIGHT_TURNS / 0.1) + 1 :])


def test_a_bot_does_not_turn_to_a_lost_enemy_that_is_far_or_behind_a_wall() -> None:
    for place, open_line in ((0.0, True), (300.0, False)):
        bots = _Bots(_hold_map(zone=(5,)))
        bots.call(QUIET, attacker=7, moved=place, seen_by=(0,))
        looks = [_looks(bots.call(QUIET + 0.1 * n, attacker=7, moved=place, open_line=open_line)) for n in range(1, 21)]
        assert looks[12:] == [None] * 8


def test_a_bot_turns_to_who_hit_it_and_to_a_shot_with_a_clear_line() -> None:
    # The attacker at 500 units hits bot 1, or fires at another bot.
    for victim, line, seconds in ((1, False, 1.0), (3, True, 0.75), (3, False, 0.0)):
        bots = _Bots(_hold_map(zone=(5,)))
        bots.call(QUIET, attacker=7)
        health = (60.0 if victim == 1 else 100.0, 100.0, 100.0)
        first = bots.call(QUIET + 0.1, attacker=7, fires_at=victim, open_line=line, health=health)
        rest = [bots.call(QUIET + 0.1 * n, attacker=7, health=health) for n in range(2, 16)]
        looked = [_looks(o) == 500.0 for o in (first, *rest)]
        assert abs(0.1 * sum(looked) - seconds) < 0.11, (victim, line)


def test_a_silencer_leaves_a_third_of_the_range() -> None:
    assert _lured(silenced=True) == 0.0


def test_a_bot_that_is_hit_knows_who_shot_it() -> None:
    bots = _Bots(_hold_map(zone=(5,)))
    bots.call(QUIET, attacker=1)
    bots.call(QUIET + 0.1, attacker=1, fires_at=1, gun=0.0, health=(60.0, 100.0, 100.0))
    assert bots.mode[0] == COMBAT
    assert np.isneginf(np.asarray(bots.state.known_at[1:, ATTACKER])).all()


def test_a_running_enemy_is_heard_and_a_still_one_is_not() -> None:
    # From 600 units away. The place is the area of the enemy: a bot that stands in it has nowhere to go.
    for moved, heard in ((200.0, True), (0.0, False)):
        bots = _Bots(_hold_map(zone=(5,)), nav=(2, 3, 4))
        bots.call(QUIET, attacker=1, moved=400.0)
        orders = bots.call(QUIET + 1.0, attacker=1, moved=400.0 + moved)
        assert (bots.mode[0] == LOOK) is heard
        assert int(orders.move_area[0]) == (1 if heard else 2)


def test_a_bot_turns_to_footsteps_with_a_clear_line_and_goes_there_only_in_combat() -> None:
    for own_shot, goes in ((-np.inf, False), (QUIET, True)):
        bots = _Bots(_hold_map(zone=(5,)), nav=(2, 3, 4))
        bots.call(QUIET, attacker=1, moved=400.0)
        bots.own_shot = own_shot
        bots.call(QUIET + 1.0, attacker=1, moved=600.0, open_line=True)
        assert (bots.mode[0] == LOOK) is goes


def test_a_bot_goes_to_the_highest_rank_first_and_to_the_nearest_of_equal_ones() -> None:
    fresh = QUIET + 9.0
    # The bot stands in area 3. A light in area 4 comes up: footsteps go first, then the light, then the nearer shot.
    bots = _Bots(_hold_map(zone=(5,)), nav=(3, 3, 3))
    bots.call(QUIET, attacker=4)
    bots.list_places((1, jaxstock.SHOT_RANK, fresh), (2, jaxstock.SHOT_RANK, fresh), (5, jaxstock.STEP_RANK, fresh))
    bots.call(QUIET + 0.1, attacker=4, lit_by=(0,))
    assert bots.listed == [5, 4, 2, 1]
    # It takes one after the other, each at once when it is through with the one before.
    for k, at in enumerate((5, 4, 2), start=2):
        assert (bots.mode[0], int(bots.state.area[0])) == (LOOK, at)
        bots.nav[0] = at
        bots.call(QUIET + k / 10, attacker=4)
    assert bots.listed == [1]
    bots.nav[0] = 1
    bots.call(QUIET + 0.6, attacker=4)
    assert (bots.mode[0], bots.listed) == (IDLE, [])


def test_a_shot_does_not_call_a_bot_off_the_footsteps_it_follows() -> None:
    bots = _Bots(_hold_map(zone=(5,), apart=2), nav=(3, 3, 3))
    bots.call(QUIET, attacker=2)
    bots.list_places((1, jaxstock.STEP_RANK, QUIET + 9.0))
    bots.call(QUIET + 0.1, attacker=2)
    for k in range(2, 30):
        bots.call(QUIET + k / 10, attacker=2, fires_at=1, ahead=True, open_line=True)
        assert bots.state.area[0] == 1
    assert bots.listed == [1, 2]


def test_a_listed_place_goes_when_it_is_old_or_near_but_only_once_another_event_tidies_the_list() -> None:
    def left(*, lit: int | None, until: float = 9.0, listed: int = 1) -> list[int]:
        bots = _Bots(_hold_map(zone=(5,)), nav=(3, 3, 3))
        bots.call(QUIET)
        bots.list_places((5, jaxstock.STEP_RANK, QUIET + 9.0), (listed, jaxstock.SHOT_RANK, QUIET + until))
        bots.call(QUIET + 0.1, attacker=lit or 6, lit_by=() if lit is None else (0,))
        return bots.listed

    assert left(lit=None, until=0.0) == [5, 1]
    assert left(lit=4, until=0.0) == [5, 4]
    assert left(lit=4) == [5, 4, 1]
    assert left(lit=4, listed=3) == [5, 4]
    # A place that is listed already, or lies within 120 units of one, does not count: area 6 is a unit from area 5.
    assert left(lit=5) == left(lit=6) == [5, 1]


@pytest.mark.parametrize("mode", [GUARD, RETAKE])
def test_a_bot_on_guard_goes_to_a_listed_place_only_after_its_guard(mode: int) -> None:
    fresh = QUIET + 9.0
    # At its place in area 3 and on the way there from area 2.
    for at in (3, 2):
        bots = _Bots(_hold_map(zone=(5,)), nav=(at, at, at))
        retakes: dict[str, Any] = {"attacker": 4, "counterattack": mode == RETAKE}
        bots.call(QUIET, **retakes)
        bots.state = bots.state._replace(
            mode=jnp.full(3, mode, jnp.int32),
            area=jnp.full(3, 3, jnp.int32),
            leave_at=jnp.full(3, QUIET + 0.5, jnp.float32),
        )
        bots.forget_places()
        bots.list_places((1, jaxstock.STEP_RANK, fresh))
        bots.call(QUIET + 0.1, **retakes)
        assert (bots.mode[0], int(bots.state.area[0]), bots.listed) == (mode, 3, [1])
        bots.call(QUIET + 0.6, **retakes)
        assert (bots.mode[0], int(bots.state.area[0])) == (LOOK, 1)


def test_the_list_holds_ten_places_and_drops_the_last_one() -> None:
    bots = _Bots(_hold_map(zone=(5,)), nav=(3, 3, 3))
    bots.call(QUIET)
    bots.list_places(*((1, jaxstock.SHOT_RANK, QUIET + 9.0) for _ in range(jaxstock.PLACES)))
    bots.call(QUIET + 0.1, attacker=4, lit_by=(0,))
    assert bots.listed == [4, *[1] * (jaxstock.PLACES - 1)]


def test_a_bot_that_loses_an_enemy_goes_on_with_its_places_after_the_fight() -> None:
    bots = _Bots(_hold_map(zone=(1,)), nav=(3, 3, 3), recognise=0.0)
    bots.call(QUIET)
    bots.list_places((1, jaxstock.STEP_RANK, QUIET + 9.0), (2, jaxstock.SHOT_RANK, QUIET + 9.0))
    bots.call(QUIET + 0.1)
    # The sight of the enemy ends the walk to the first place, and the place where it lost them goes on the list.
    now, _ = bots.begins(QUIET + 0.2, attacker=4, seen_by=(0,))
    assert (bots.mode[0], bots.listed) == (COMBAT, [2])
    bots.call(now + 0.1, attacker=4)
    assert (bots.mode[0], bots.listed) == (COMBAT, [4, 2])
    # Once it knows of nobody any more it looks at those.
    bots.state = bots.state._replace(known_at=jnp.full((3, 4), -jnp.inf))
    bots.call(now + 0.2)
    assert (bots.mode[0], int(bots.state.area[0])) == (LOOK, 4)


def test_half_of_the_deaths_a_bot_sees_draw_it_to_the_place() -> None:
    drawn = 0
    for seed in range(40):
        bots = _Bots(_hold_map(zone=(5,)), seed)
        bots.call(QUIET, mates=True)
        orders = bots.call(QUIET + 0.1, mates=True, alive=(True, False, True))
        drawn += int(orders.move_area[0]) == 3
    assert 0.3 < drawn / 40 < 0.7


def test_in_a_counterattack_the_bots_hold_hiding_spots_of_the_zone_and_later_all_hunt() -> None:
    # Area 2 has one hidden spot, area 1 only an exposed one.
    bots = _Bots(_hold_map(zone=(1, 2), spots={1: (8,), 2: (1, 8)}), nav=(3, 3, 3))
    orders = bots.call(QUIET, attacker=5, counterattack=True)
    assert bots.mode == [RETAKE] * 3
    assert list(orders.move_area) == [2, 2, 2]
    bots.nav = [2, 2, 2]
    t = QUIET
    for _ in range(int(HUNT_FROM[1]) + 6):
        t += 1.0
        bots.call(t, attacker=5, counterattack=True)
        if t - QUIET < HUNT_FROM[0]:
            assert bots.mode == [RETAKE] * 3
    assert bots.mode == [LOOK] * 3
    assert list(np.asarray(bots.state.area)) == [5, 5, 5]


# The game's own settings, and those of our servers with the respawn plugin's layer (``betterbots.cfg``), with which the
# engine-check runs measured the game's bot.
GAME, OURS = (stock_params(name).low for name in ("default", "plugin"))


def _off(distance: float, seen: float, light: float = 1.0) -> float:
    """The aim offset of a bot whose head is still."""
    return float(aim_offset(GAME, distance, light, seen, 1.0))


def test_the_aim_settles_in_a_straight_line_with_the_time_in_sight() -> None:
    # At 1,000 units: 70 units at first, gone after 3.18 s.
    assert _off(1000.0, 0.0) == pytest.approx(70.0)
    settle = 0.85 + (9.0 - 0.85) * 1000 / 3500
    assert _off(1000.0, settle / 2) == pytest.approx(35.0)
    assert _off(1000.0, settle) == 0.0
    # It goes on growing past 3,500 units.
    assert _off(7000.0, 0.0) == pytest.approx(190.0)


def test_a_dark_area_makes_the_aim_worse_for_longer() -> None:
    assert _off(1000.0, 0.0, light=0.0) == pytest.approx(1.4 * 70.0)
    assert _off(1000.0, 3.2, light=0.0) > 0.0 == _off(1000.0, 3.2)
    assert _off(1000.0, 0.0, light=0.5) == pytest.approx(1.2 * 70.0)


def test_a_moving_head_keeps_the_aim_off_until_it_was_still_for_a_second() -> None:
    assert [float(aim_offset(GAME, 300.0, 1.0, 60.0, still)) for still in (0.0, 0.5, 1.0)] == [50.0, 25.0, 0.0]


@pytest.mark.parametrize("eye", [69.0, 53.0, 16.0])
@pytest.mark.parametrize("distance", [141.0, 300.0, 1000.0])
def test_a_stock_bot_looks_from_its_eye_to_the_bone(distance: float, eye: float) -> None:
    """The bone of a standing target that faces the bot lies 8.7 units behind its centre line. The line from the eye
    to the bone passes the centre line, where the hit test meets the bullet, between the two heights: in the game's
    own bullets 45.0 units up from a prone bot 141 units away and 47.0 from a standing one 854 away."""
    degrees = aim_error(jnp.float32(distance), jnp.int32(0), jnp.float32(0.0), jnp.float32(0.0), eye)
    middle = bullet_hits.committed_map().middle("stand", "stomach")
    height = middle + distance * np.tan(np.radians(float(degrees[1])))
    assert height == pytest.approx((46.75 * distance + eye * 8.7) / (distance + 8.7), abs=0.01)


def test_the_aim_error_points_from_the_middle_of_the_hull_past_the_bone() -> None:
    def point(stance: int, off: float, turn: float = 0.0) -> np.ndarray[Any, Any]:
        """Where the bot points, units to the target's left and above its feet, for a target far away."""
        far, turned = 1e5, jnp.float32(np.radians(turn))
        degrees = np.asarray(aim_error(jnp.float32(far), jnp.int32(stance), jnp.float32(off), turned), np.float64)
        middle = bullet_hits.committed_map().middle(bullet_hits.STANCES[stance], "stomach")
        # The bullets turn the shooter's left into the side of a target that faces them with the same sign.
        sign = bullet_hits.seen_view(0.0, np)[1]
        return far * np.tan(np.radians(degrees)) * np.array([sign, 1.0]) + np.array([0.0, middle])

    assert point(0, 0.0) == pytest.approx([4.0, 46.75], abs=0.05)
    assert point(1, 0.0) == pytest.approx([13.1, 21.6], abs=0.05)
    # A bone 4 units to the side and 10.75 above the middle, of which half counts. All 30 units are across the line.
    long = np.hypot(4.0, 5.375)
    assert point(0, 30.0) == pytest.approx([4.0 + 30.0 * 4.0 / long, 46.75 + 30.0 * 5.375 / long], abs=0.1)
    # In the game's tries the largest error was 22 units to the target's right and 46 up, with its body turned.
    assert np.hypot(*(point(0, 50.0, 45.0) - point(0, 0.0, 45.0))) == pytest.approx(50.0, abs=0.1)
    # The bone hangs on the body: measured 8.3 to the left and 2.5 to the right with the body turned 45 degrees.
    assert point(0, 0.0, -45.0)[0] == pytest.approx(8.3, abs=1.0)
    assert point(0, 0.0, 45.0)[0] == pytest.approx(-2.5, abs=1.0)


def test_the_body_of_a_standing_target_stays_behind_its_view_and_a_moving_one_turns_with_it() -> None:
    def body(before: float, view: float, speed: float) -> float:
        return float(np.degrees(body_behind(np, np.radians(before), np.radians(view), speed)))

    assert body(0.0, 30.0, 0.0) == pytest.approx(0.0)
    assert body(0.0, 90.0, 0.0) == pytest.approx(45.0)
    assert body(0.0, -90.0, 0.0) == pytest.approx(-45.0)
    assert body(170.0, -170.0, 0.0) % 360.0 == pytest.approx(170.0)
    assert body(0.0, 90.0, 100.0) == pytest.approx(90.0)


def test_the_time_in_sight_adds_up_over_two_sights_and_starts_again_after_the_bot_forgot() -> None:
    def seen_for(gap: float) -> float:
        bots = _Bots(_hold_map())
        for i in range(round((4.0 + gap) * 10) + 1):
            seen = i <= 20 or i > 20 + round(gap * 10)
            bots.call(QUIET + i / 10, attacker=3, seen_by=(0,) if seen else ())
        return float(bots.state.seen_for[0, ATTACKER])

    assert seen_for(5.0) == pytest.approx(4.0, abs=0.2)
    assert seen_for(31.0) == pytest.approx(2.0, abs=0.2)


def test_the_attack_delay_and_the_time_of_a_still_head_grow_with_the_distance() -> None:
    for settings, distance, seconds in ((GAME, 1000.0, 0.26), (OURS, 1000.0, 0.225), (OURS, 2500.0, 0.75)):
        assert float(first_shot_delay(settings, distance)) == pytest.approx(seconds, abs=1e-4)
    assert [float(steady_seconds(d)) for d in (100.0, 500.0, 1750.0, 3000.0, 5000.0)] == pytest.approx(
        [0.0, 0.3, 0.525, 0.75, 0.75]
    )


def test_the_attack_delay_goes_by_the_class_of_the_gun() -> None:
    def delay(gun: str, distance: float) -> float:
        return float(first_shot_delay(OURS, distance, BOT_ATTACK_RANGES[gun]))

    hip, desired, longest = 0.5625, 0.225, 0.75
    assert [delay("smg", d) for d in (300.0, 450.0, 500.0, 1000.0)] == pytest.approx([hip, desired, longest, longest])
    assert [delay("rifle_automatic_fire", d) for d in (450.0, 550.0, 1000.0)] == pytest.approx([hip, desired, longest])
    assert delay("rifle_controlled_fire", 1000.0) == pytest.approx(desired)
    # The desired range of a shotgun ends before its hip-fire range.
    assert [delay("shotgun", d) for d in (350.0, 400.0)] == pytest.approx([hip, longest])


def test_every_gun_of_the_drawn_kits_has_attack_ranges() -> None:
    pool = kit_draw.Pool.live()
    kits = [pool.legal(team, name) for name, row in pool.classes["classes"].items() for team in row["team"]["value"]]
    guns = {gun for kit in kits for slot in kit.guns.values() for gun in slot} | {
        gun for kit in kits for gun in kit.launchers
    }
    assert len(guns) > 40
    assert {weapon_stats.load()["weapons"][gun]["class"] for gun in guns} <= set(BOT_ATTACK_RANGES)
    views = JaxPolicies.__new__(JaxPolicies)
    views._gun_facts(["weapon_aks74u", None, "none"])
    assert np.asarray(views._gun_attacks).tolist() == [
        list(BOT_ATTACK_RANGES[c]) for c in ("smg", "rifle_controlled_fire", "rifle_controlled_fire")
    ]
    with pytest.raises(ValueError, match="weapon_nobody_knows"):
        views._gun_facts(["weapon_nobody_knows"])


@pytest.mark.parametrize(("gun", "fires"), [("pistol", False), ("shotgun", False), ("rifle_automatic_fire", True)])
def test_a_bot_does_not_fire_beyond_the_longest_range_of_its_gun(gun: str, fires: bool) -> None:
    # 2,100 units.
    bots = _Bots(_hold_map())
    calls = [bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), moved=1100.0, attacks=gun).fire[0] for i in range(120)]
    assert any(map(bool, calls)) == fires


def _watch(bots: _Bots, places: list[int]) -> list[float]:
    """How many units off bot 1 aims in each decision, with the attacker it sees in one area of `places` at each."""
    off = []
    for i, area in enumerate(places):
        bots.call(QUIET + i / 10, attacker=area, seen_by=(0,))
        off.append(float(bots.state.off[0]))
    return off


def test_a_head_that_turned_fast_brings_the_error_of_a_moving_head_back() -> None:
    # The bot stands between areas 3 and 7, so the change of area turns its head by half a circle.
    off = _watch(_Bots(_hold_map()), [3] * 80 + [7] * 30)
    assert max(off[70:80]) < 1.0
    # The head needs its tracking time to get there: no jump at once, and the largest error after some decisions.
    assert off[80] < 10.0
    assert 25.0 < max(off[80:90]) <= 50.0
    assert max(abs(o) for o in off[100:]) < 5.0


def test_a_head_that_turns_slowly_stays_still() -> None:
    bots, off = _Bots(_hold_map()), []
    for i in range(110):
        # Along the line of sight: the distance changes and the direction does not.
        bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), moved=20.0 * max(i - 80, 0))
        off.append(float(bots.state.off[0]))
    assert max(off[80:]) < 1.0


def test_the_aim_follows_the_settling_error_with_the_lag_of_the_head() -> None:
    server: dict[str, Any] = dict(PLUGIN_SETTINGS)
    off = _watch(_Bots(_hold_map(), **server), [3] * 60)
    wanted = [float(aim_offset(OURS, 1000.0, 1.0, i / 10, 9.0)) for i in range(60)]
    # The head follows with a lag: where the error alone would be gone, a rest is left, and a second later it is gone.
    gone = next(i for i, w in enumerate(wanted) if w == 0.0)
    assert off[gone] > 1.0
    assert max(abs(o) for o in off[gone + 10 :]) < 1.0


def _shots(bots: _Bots, seconds: float) -> list[bool]:
    """Whether bot 1 fires in each decision while it sees an attacker 1,000 units away."""
    return [bool(bots.call(QUIET + i / 10, attacker=3, seen_by=(0,)).fire[0]) for i in range(int(seconds * 10))]


def test_a_calm_bot_of_our_servers_fires_once_its_head_was_still_and_then_holds_the_trigger() -> None:
    server: dict[str, Any] = dict(PLUGIN_SETTINGS)
    # Its attack in place lasts at least 8 s.
    fired = _shots(_Bots(_hold_map(), **server), 8.5)
    # It recognises its enemy after 0.8 x 0.8 s, thinks twice, attacks and turns to them, and then its head must be
    # still for 0.39 s. The attack delay of 0.225 s runs from the first sight and is over long before.
    assert fired.index(True) == 13
    # Each decision in which all is well presses the trigger again, so without a kick there is no pause.
    assert all(fired[13:])


@pytest.mark.parametrize(("delay", "first"), [(0.01, 16), (10.0, 26)])
def test_the_attack_delay_runs_beside_the_recognition_and_the_still_head(delay: float, first: int) -> None:
    # Recognition ends after 1 s, the attack begins two thinks later and the head is still 0.39 s after that. The attack
    # delay is 0.26 times `delay` here.
    assert _shots(_Bots(_hold_map(), recognise=1.0, attack_delay=delay), 4.0).index(True) == first


def test_a_bot_does_not_turn_to_an_enemy_before_it_recognises_them() -> None:
    bots = _Bots(_hold_map(), recognise=1.0)
    aims = [int(bots.call(QUIET + i / 10, attacker=3, seen_by=(0,)).aim_agent[0]) for i in range(15)]
    # Its fight begins with the recognition, and its attack two thinks later.
    turns = aims.index(ATTACKER)
    assert 10 < turns <= 13
    assert aims[turns:] == [ATTACKER] * (15 - turns)


def test_a_bot_holds_its_trigger_for_a_bursts_time_after_it_last_aimed_well() -> None:
    bots, fired = _Bots(_hold_map(), burst_min=1.0, burst_max=1.0), []
    for i in range(80):
        # After 5 s something turns its view 20 degrees away.
        fired.append(bool(bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), view=(20.0 * (i >= 50), 0.0)).fire[0]))
    assert all(fired[40:59])
    assert not any(fired[60:])


@pytest.mark.parametrize(("kick", "fires"), [(0.8, True), (2.0, False)])
def test_a_bot_does_not_press_the_trigger_while_the_kick_holds_its_gun_off(kick: float, fires: bool) -> None:
    # Two thirds of the target's width are 1.2 degrees at 1,000 units, and 1.8 while the enemy is new.
    assert float(jaxstock.aim_tolerance(jnp.float32(1000.0), 9.0, 9.0)) == pytest.approx(1.22, abs=0.01)
    middle = aim_error(jnp.float32(1000.0), jnp.int32(0), jnp.float32(0.0))
    bots, fired = _Bots(_hold_map()), []
    for i in range(60):
        call = bots.call(
            QUIET + i / 10, attacker=3, seen_by=(0,), view=(float(middle[0]), float(middle[1])), aim_punch=kick
        )
        fired.append(bool(call.fire[0]))
    # Its aim error is gone after 3.2 s. Before that it wants to aim too high, and a kick can bring its gun just there.
    assert any(fired[40:]) == fires


def test_a_new_enemy_widens_the_aim_a_bot_fires_with() -> None:
    def times(distance: float, seen: float, steady: float) -> float:
        wide, narrow = (jaxstock.aim_tolerance(jnp.float32(distance), *t) for t in ((seen, steady), (9.0, 9.0)))
        return float(jnp.tan(jnp.radians(wide)) / jnp.tan(jnp.radians(narrow)))

    assert times(1000.0, 0.0, 9.0) == pytest.approx(1.5)
    assert times(1000.0, 0.2, 9.0) == pytest.approx(1.25)
    assert times(350.0, 0.0, 9.0) == pytest.approx(1.25)
    # A head that still turns keeps it wide, but not after 0.8 s of sight.
    assert times(1000.0, 0.7, 0.0) == pytest.approx(1.5)
    assert times(1000.0, 0.9, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("distance", "crouched", "moves"), [(300.0, (0,), True), (300.0, (), False), (1000.0, (0,), False)]
)
def test_a_crouched_bot_that_stands_up_near_its_enemy_moves_its_head(
    distance: float, crouched: tuple[int, ...], moves: bool
) -> None:
    bots, off = _Bots(_hold_map()), []
    for i in range(100):
        bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), moved=distance - 1000.0, crouched=crouched)
        off.append(float(bots.state.off[0]))
    assert (max(off[50:]) > 10.0) == moves


def _arousal(bots: _Bots, start: float, seconds: int, **call: Any) -> list[float]:
    """The arousal of bot 1 at the end of each of `seconds` seconds."""
    levels = []
    for i in range(seconds * 10):
        bots.call(start + i / 10, **call)
        levels.append(float(bots.state.arousal[0]))
    return levels[9::10]


def test_fire_and_a_fight_excite_a_bot_and_quiet_calms_it() -> None:
    # The enemy it watches does not make it fire before its attack delay is over.
    bots = _Bots(_hold_map(), attack_delay=100.0)
    # It is in a fight from its second decision on: a quarter each second, up to 5.
    assert _arousal(bots, QUIET, 4, attacker=3, seen_by=(0,)) == [0.0, 0.25, 0.5, 0.75]
    assert _arousal(bots, QUIET + 4, 30, attacker=3, seen_by=(0,))[-1] == 5.0
    firing = _Bots(_hold_map())
    assert _arousal(firing, QUIET, 12, attacker=3, seen_by=(0,))[-1] > 4.0
    # Nobody to fight: it falls by a quarter each second. A dead bot is calm.
    firing.state = firing.state._replace(known_at=jnp.full((3, 4), -jnp.inf), mode=jnp.zeros(3, jnp.int32))
    firing.state = firing.state._replace(in_combat=jnp.zeros(3, jnp.bool_))
    high = float(firing.state.arousal[0])
    late = _arousal(firing, QUIET + 40, 4)
    assert late == [high - 0.25 * i for i in range(1, 5)]
    firing.call(QUIET + 50, alive=(False, True, True))
    assert float(firing.state.arousal[0]) == 0.0


def test_a_flashed_bot_gets_no_excitement_from_shots_it_does_not_fire() -> None:
    free, stopped = (_Bots(_hold_map()) for _ in range(2))
    assert _arousal(free, QUIET, 6, attacker=3, seen_by=(0,))[-1] > 1.25
    # Stopped before it began to fight, it stays calm.
    assert _arousal(stopped, QUIET, 6, attacker=3, seen_by=(0,), flashed=(0,)) == [0.0] * 6
    assert np.isneginf(float(stopped.state.fired_at[0]))


def test_suppression_excites_a_bot_that_has_no_enemy() -> None:
    assert _arousal(_Bots(_hold_map()), QUIET, 4, suppression=36.0) == [0.5, 1.0, 1.5, 2.0]
    assert _arousal(_Bots(_hold_map()), QUIET, 4, suppression=35.0) == [0.0] * 4
    assert _arousal(_Bots(_hold_map()), QUIET, 30, suppression=80.0)[-1] == 7.0


def test_a_bots_arousal_sets_the_speed_of_its_head_and_of_its_recognition() -> None:
    levels = jnp.asarray([0.0, 2.75, 5.0, 7.5, 10.0, 12.5])
    factor = np.asarray(jaxstock.arousal_factor(levels, 1.9, 1.6, 0.85))
    assert factor == pytest.approx([1.9, 1.78, 1.6, 1.3, 0.85, 0.85])
    server: dict[str, Any] = dict(PLUGIN_SETTINGS)

    def play(level: float) -> tuple[int, float]:
        """The decision of bot 1's first shot at a new enemy, and how far off its aim is two seconds after it began."""
        bots = _Bots(_hold_map(spots={1: (1,)}), **server)
        bots.call(QUIET)
        bots.state = bots.state._replace(arousal=jnp.full(3, level))
        fired, off = [], []
        for i in range(1, 30):
            fired.append(bool(bots.call(QUIET + i / 10, attacker=3, seen_by=(0,)).fire[0]))
            off.append(float(bots.state.off[0]))
        return fired.index(True), off[20]

    (calm_shot, calm_off), (excited_shot, excited_off) = play(0.0), play(10.0)
    assert excited_shot < calm_shot
    assert excited_off < calm_off


def _glides(
    level: float, looked_at: tuple[float, float] = (0.0, 1000.0), decisions: int = 40, walks: float = 0.0, seed: int = 0
) -> list[float]:
    """How many degrees to the side bot 1 points off its enemy, 1,000 units ahead, in each decision from when it
    recognised them. It looked at the point `looked_at` from it before (ahead and to the left), its arousal is `level`,
    and its view follows its orders. The enemy goes `walks` units along the line of sight in each decision."""
    server: dict[str, Any] = dict(PLUGIN_SETTINGS)
    bots, view, off = _Bots(_hold_map(spots={1: (1,)}), seed, **server), (0.0, 0.0), []
    bots.call(QUIET, view=view)
    ahead, left = looked_at
    point = jnp.asarray([CENTRES[2] + ahead, left, 0.0])
    bots.state = bots.state._replace(arousal=jnp.full(3, level), look_at=jnp.tile(point, (3, 1)))
    for i in range(1, decisions):
        calls = bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), view=view, moved=walks * i)
        if int(calls.aim_agent[0]) >= 0:
            view = (float(calls.aim_error[0, 0]), float(calls.aim_error[0, 1]))
            off.append(abs((view[0] + 180.0) % 360.0 - 180.0))
        else:
            # Until it recognises the enemy, the point stays where it was.
            np.testing.assert_allclose(bots.state.look_at[0], point)
    return off


def test_the_head_glides_to_a_new_enemy_in_its_tracking_time() -> None:
    arrives = {}
    for level, tracking in ((0.0, 0.76), (10.0, 0.34)):
        off = _glides(level)
        # The first order leads at most a tenth of a second along the way, and no order jumps to the enemy.
        assert off[0] > 45.0
        arrives[level] = (next(i for i, o in enumerate(off) if o < 10.0) + 1) / 10
        # It gets there in one tracking time. Where the speed is set anew before that, the rest takes one more.
        assert 0.8 * tracking <= arrives[level] <= 2.0 * tracking + 0.1
        assert max(off[20:]) < 1.0
    assert arrives[10.0] < arrives[0.0]


def test_the_head_swings_to_where_the_bot_looked_before_it_comes_to_the_enemy() -> None:
    # Straight behind it, four times as far away as the enemy: the point is behind it for four fifths of the way.
    off = _glides(10.0, (-4000.0, 0.0))
    assert off[:2] == pytest.approx([180.0, 180.0], abs=2.0)
    assert max(off[4:]) < 10.0
    # Straight ahead there is nothing to turn, where the head stops at the enemy.
    assert min(max(_glides(10.0, (5000.0, 0.0), 12, seed=seed)) for seed in range(6)) < 5.0


def test_a_head_whose_speed_is_set_late_goes_past_a_near_enemy() -> None:
    # The point comes from far ahead and moves on for up to 1.2 tracking times: a fifth of its way past the enemy, and
    # so behind the bot. The game's bots turned round like that at 300 units in the dark room.
    state = stock_state(1, 2)._replace(renew_at=jnp.zeros(1), glide_rate=jnp.zeros((1, 3)))
    settings: Any = SimpleNamespace(tracking=jnp.full(1, 0.4))
    aware, off, gap = jnp.ones(1, bool), jnp.zeros(1), jnp.asarray([[5000.0, 0.0, 0.0]])
    seen = []
    for i in range(12):
        times = jnp.asarray([[0.05, 0.1]])
        passed = jnp.full(1, 0.1)
        head, gap, way = jaxstock._follow(state, settings, i / 10, passed, aware, off, gap, off, jnp.ones(1), times)
        # The way within the step ends where the step ends.
        np.testing.assert_allclose(way[1][:, -1], gap, atol=1e-3)
        np.testing.assert_allclose(way[0][:, -1], head.off, atol=1e-3)
        state = state._replace(drift=head.drift, renew_at=head.renew_at, glide_rate=head.glide_rate)
        seen.append(float(gap[0, 0]))
    # The speed changes at 0.48 s, within a step: a fifth of the way past the enemy, then back.
    assert seen[3] == pytest.approx(0.0, abs=1.0)
    assert seen[4] == pytest.approx(-1000.0 * (1.0 - 0.02 / 0.4), abs=1.0)
    assert abs(seen[-1]) < 210.0


def test_a_look_at_the_same_enemy_is_refused_until_the_head_was_still_for_a_while() -> None:
    def ends(turned_at: float) -> tuple[list[float], list[bool]]:
        """When the look ends after each decision, and whether the head was on its point, for a head that comes to its
        point after 0.2 s and turned fast for the last time at `turned_at`."""
        state, until, on = stock_state(1, 2), [], []
        for i in range(13):
            now = jnp.float32(i / 10)
            still = jnp.full(1, min(turned_at, i / 10), jnp.float32)
            begins, there = jnp.full(1, i == 0), jnp.full(1, i >= 2)
            tracks_until, sighted, _ = jaxstock._look_again(state, now, still, begins, there)
            state = state._replace(tracks_until=tracks_until, sighted=sighted, time=now)
            until.append(float(tracks_until[0]))
            on.append(bool(sighted[0]))
        return until, on

    late, on = ends(0.5)
    assert on == [False] * 2 + [True] * 11
    # Asked at 0.28 and 0.56 s it is refused. At 0.84 s the head was still for 0.34 s, so the look goes on from there.
    assert late[:9] == pytest.approx([jaxstock.LOOK_LASTS] * 9)
    assert late[9] == pytest.approx(3 * jaxstock.LOOK_ASKED + jaxstock.LOOK_LASTS)
    # On a retreat the look is longer, so the head comes to rest before it ends.
    state = stock_state(1, 2)._replace(tracks_until=jnp.full(1, 1.0), sighted=jnp.ones(1, bool), time=jnp.float32(0.8))
    no, yes, turned = jnp.zeros(1, bool), jnp.ones(1, bool), jnp.full(1, 0.5)
    retreats, _, asks = jaxstock._look_again(state, jnp.float32(0.9), turned, no, yes, yes)
    assert bool(asks[0])
    assert float(retreats[0]) == pytest.approx(3 * jaxstock.LOOK_ASKED + jaxstock.SCARED_LOOK_LASTS)
    # The looks at an enemy follow each other without a gap where the head is still from the start.
    still, _ = ends(-1.0)
    assert all(until > i / 10 for i, until in enumerate(still))


def test_a_head_whose_look_ended_stays_where_it_is() -> None:
    # It is 5 degrees beside its enemy, and it was on its point before.
    bots = _Bots(_hold_map())
    for i in range(30):
        bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), view=(0.0, 0.0))
    time = QUIET + 3.0
    turned = bots.state._replace(still=jnp.full(3, time), sighted=jnp.ones(3, bool))
    bots.state = turned._replace(tracks_until=jnp.full(3, time - 0.2))
    calls = bots.call(time, attacker=3, seen_by=(0,), view=(5.0, 1.0))
    np.testing.assert_allclose(calls.aim_error[0], [5.0, 1.0], atol=0.05)
    # A look that still lasts brings the head back.
    bots.state = turned._replace(tracks_until=jnp.full(3, time + 1.0))
    calls = bots.call(time, attacker=3, seen_by=(0,), view=(5.0, 1.0))
    assert abs(float(calls.aim_error[0, 0])) < 4.0


def test_a_bot_looks_ahead_on_its_way_and_a_new_life_starts_at_the_origin() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, view=(90.0, 0.0))
    bots.nav[0] = 3
    bots.call(QUIET + 0.1, view=(90.0, 0.0))
    np.testing.assert_allclose(bots.state.look_at[0], [CENTRES[3], jaxstock.LOOK_AHEAD, 0.0], atol=0.1)
    # It stands: the point stays, wherever the bot turns.
    bots.call(QUIET + 0.2, view=(0.0, 0.0))
    np.testing.assert_allclose(bots.state.look_at[0], [CENTRES[3], jaxstock.LOOK_AHEAD, 0.0], atol=0.1)
    bots.call(QUIET + 0.3, view=(0.0, 0.0), alive=(False, True, True))
    # It comes back somewhere else. That was no walk.
    bots.nav[0] = 2
    bots.call(QUIET + 0.4, view=(0.0, 0.0), respawned=(0,))
    np.testing.assert_allclose(bots.state.look_at[0], 0.0)


def test_the_head_turns_as_fast_as_the_games_bot() -> None:
    # A bot of our servers in a fight. The recorded heads turned 10.0, 11.5, 13.0, 14.3, 15.8, 17.2, 18.7, 20.0 and
    # 21.6 degrees in the ticks before they had their full speed, and then 23.0 in up to six ticks in a row.
    rate = jaxstock.HEAD_SPEED[0] * PLUGIN_SETTINGS["turn_high"]

    def step(tick: float, off: float, *, sighted: bool = False) -> Any:
        wanted = jnp.asarray([off - 170.0, 0.0])
        return jaxmotor.bot_head_limit(rate, tick / 64, jnp.asarray([-170.0, 0.0]), wanted, sighted) / 64

    recorded = [10.0, 11.5, 13.0, 14.3, 15.8, 17.2, 18.7, 20.0, 21.6]
    np.testing.assert_allclose([step(k, 150.0)[0] for k in range(7, 16)], recorded, atol=0.15)
    np.testing.assert_allclose(step(16, 150.0), [23.0, 11.5], atol=0.01)
    np.testing.assert_allclose(step(60, 46.0), [23.0, 11.5], atol=0.01)
    # Near its goal it slows down, with its sights up it does not.
    np.testing.assert_allclose(step(60, 0.0)[0], 23.0 * np.sin(np.pi / 2 * 0.02), atol=0.01)
    assert 2.0 < step(60, 10.0)[0] < 3.0
    np.testing.assert_allclose(step(60, 10.0, sighted=True), [23.0, 11.5], atol=0.01)

    # A step of the simulator holds six server ticks: it starts slowly, and it does not run past the slow end. The first
    # turn comes one tick after the order: recorded heads were 1.4 degrees on their way after one tick, 30.2 after six
    # and 40.3 after seven, and a step lasts 6.4 of those ticks.
    def turn(turns_for: float, off: float) -> float:
        view, wanted = jnp.zeros(2), jnp.asarray([off, 0.0])
        return float(jaxmotor.bot_head_turn(rate, turns_for, view, wanted, sighted=False, dt=0.1)[0])

    assert turn(0.0, 170.0) == pytest.approx(30.2 + 0.4 * (40.3 - 30.2), rel=0.01)
    assert turn(0.25, -179.0) == pytest.approx(-147.2, abs=0.1)
    assert 20.0 < turn(0.25, 30.0) < 29.0


def test_the_head_goes_on_to_an_enemy_out_of_sight_until_its_look_ends() -> None:
    server: dict[str, Any] = dict(PLUGIN_SETTINGS)
    bots, view = _Bots(_hold_map(), 0, **server), (0.0, 0.0)
    bots.call(QUIET, view=view)
    seen = [bots.call(QUIET + i / 10, attacker=3, seen_by=(0,), view=view) for i in range(1, 15)]
    assert int(seen[-1].aim_agent[0]) >= 0
    for i in range(15, 25):
        calls = bots.call(QUIET + i / 10, attacker=3, seen_by=(), view=view, open_line=True)
        # The last sight was at 1.4 s.
        assert (int(calls.aim_agent[0]) >= 0) == (i / 10 - 1.4 < jaxstock.KEEPS_AIM - 0.01)
        assert not bool(calls.fire[0])


def test_the_head_does_not_lag_behind_an_enemy_that_moves_on() -> None:
    assert max(_glides(10.0, walks=20.0)[20:]) < 1.0


def test_a_burst_climbs_as_the_games_bots_measured_it() -> None:
    # Median degrees off the target of rounds 1, 3, 5 and 8 of a burst at 2,500 units, in the game with our settings.
    measured = {1: 0.7, 3: 1.5, 5: 2.2, 8: 3.0}
    bots, table, one = 64, bot_recoil("weapon_aks74u"), jnp.int32(1)
    keys = jax.random.split(jax.random.key(0), (8, bots))
    punch = level0recoil.initial(bots)
    shoot = jax.vmap(lambda state, key: level0recoil.after_shots(table, state, one, key, 0.092, aimed=1.0)[0])
    for number in range(1, 9):
        settled = np.degrees(
            np.arctan(float(aim_offset(OURS, 2500.0, 1.0, 1.6 + number / 10, 0.7 + number / 10)) / 2500)
        )
        if number in measured:
            climb = float(np.median(np.asarray(punch.pitch)))
            assert np.hypot(climb, settled) == pytest.approx(measured[number], abs=0.45), number
        punch = shoot(punch, keys[number - 1])


def test_a_bot_goes_to_the_enemy_whose_weapon_light_it_notices() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET)
    orders = bots.call(QUIET + 0.1, attacker=5, lit_by=(1,))
    assert bots.mode == [IDLE, LOOK, IDLE]
    assert int(orders.move_area[1]) == 5


def test_a_bot_in_place_draws_its_posture_with_the_measured_shares_and_stands_when_it_is_suppressed() -> None:
    def shares(suppression: float | None) -> list[float]:
        bots = [_Bots(_hold_map(), seed) for seed in range(40)]
        calls = [b.all_begin(QUIET, attacker=3, suppression=suppression)[1] for b in bots]
        found = np.concatenate([np.asarray(orders.stance) for orders in calls])
        return [float((found == k).mean()) for k in range(3)]

    for found, near, far in zip(shares(None), *(measured for _, measured in POSTURES), strict=True):
        assert min(near, far) - 0.12 < found < max(near, far) + 0.12
    assert shares(50.0) == shares(None)
    assert shares(100.0) == [1.0, 0.0, 0.0]


def test_the_shares_of_the_postures_lie_on_a_line_between_the_two_measured_distances() -> None:
    draws = jnp.linspace(0.0, 0.9999, 4000)

    def shares(distance: float) -> np.ndarray[Any, Any]:
        found = np.asarray(drawn_posture(jnp.full(4000, distance), draws))
        return np.array([(found == k).mean() for k in range(3)])

    near, far = (np.asarray(measured) for _, measured in POSTURES)
    np.testing.assert_allclose([shares(50.0), shares(300.0)], [near, near], atol=0.001)
    np.testing.assert_allclose([shares(1000.0), shares(3000.0)], [far, far], atol=0.001)
    np.testing.assert_allclose(shares(650.0), (near + far) / 2.0, atol=0.001)


def test_a_bot_draws_its_posture_again_at_the_measured_rate() -> None:
    changes = seconds = 0.0
    for seed in range(4):
        bots = _Bots(_hold_map(), seed)
        calls = [bots.call(QUIET + i / 10, attacker=3, seen_by=(0, 1, 2)).stance for i in range(200)]
        changes += float((np.diff(np.stack([np.asarray(c) for c in calls]), axis=0) != 0).sum())
        seconds += 3 * 19.9
    # A new draw changes the posture when it is another one: 1 minus the sum of the squared shares.
    other = [1.0 - sum(share**2 for share in measured) for _, measured in POSTURES]
    assert POSTURE_AGAIN * min(other) * 0.6 < changes / seconds < POSTURE_AGAIN * max(other) * 1.4


def test_a_bot_whose_orders_take_it_to_another_area_stands_while_it_fires() -> None:
    prone, crouch = STANCES.index("prone"), STANCES.index("crouch")
    # In place with no area and with its own, then on its way to area 7.
    found = np.asarray(attack_stance(np.array([crouch, prone, prone]), np.array([-1, 3, 7]), np.array([3, 3, 3])))
    assert found.tolist() == [crouch, prone, STANCES.index("stand")]


def test_a_range_of_settings_draws_each_one_once_a_round() -> None:
    found = []
    for seed in range(12):
        bots = _Bots(_hold_map(), seed)
        # A range whose ends differ in every setting that the plugin's layer changes.
        bots.params = StockParams(stock_params("default").low, stock_params("plugin").low)
        bots.call(QUIET)
        first = np.asarray(bots.state.drawn)
        bots.call(QUIET + 0.1)
        assert (np.asarray(bots.state.drawn) == first).all()
        found.append(first)
    assert np.ptp(np.stack(found), axis=0).min() > 0.4
    assert stock_params("server").low == stock_params("server").high
    # Training draws from the game's values to those of the plugin's layer, so that switching it on needs no training.
    drawn = stock_params("drawn")
    assert drawn.low == stock_params("default").low
    assert drawn.high == stock_params("plugin").high
    # The kick of the gun goes to the engagement with the orders.
    kick = float(bots.call(QUIET + 0.2).view_kick[0])
    low, high = sorted((STOCK_SETTINGS["view_kick"][0], PLUGIN_SETTINGS["view_kick"]))
    assert kick == pytest.approx(0.8 - 0.5 * found[-1][StockSettings._fields.index("view_kick")], abs=1e-5)
    assert low <= kick <= high
    assert StockSettings._fields == tuple(STOCK_SETTINGS)


def test_every_bot_drops_its_task_when_the_next_stage_begins() -> None:
    bots = _Bots(_hold_map())
    bots.call(QUIET, attacker=1)
    assert bots.mode == [LOOK] * 3
    bots.call(QUIET + 0.1, attacker=1, stage=1)
    assert bots.mode == [IDLE] * 3


def test_a_bot_follows_an_enemy_only_where_its_spawn_reaches() -> None:
    assert reached_areas(_hold_map(), 0) == [1, 2, 3, 4, 5]
    assert set(named_areas(stock_tables(_hold_map()))) == {1, 2, 3, 4, 5, 6}


def test_defender_reaction_and_rate_scale_reach_the_engagement() -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 50.0], rate_scales=[1000.0, 1000.0])
    batch = JaxBatch(sim, agents, seed=1, rounds=2, time_limit=5.0, hooks=(engagement,), ends_on_arrival=False)
    batch.run()
    assert batch.alive[:, 0].all()
    assert not batch.alive[:, 1].any()


MIDDLE = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]


def _play(vector: list[float], seed: int = 5, sim: SimMap | None = None, time_limit: float = 120.0) -> bytes:
    sim = corridor_map() if sim is None else sim
    inputs = fit_inputs(vector)
    teams = [ATTACK] * 4 + [DEFEND] * 3
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    spawn = {ATTACK: stage.attacker_spawn.nav_areas[0], DEFEND: stage.defender_spawn.nav_areas[0]}
    agents = [AgentSpec(t, ((spawn[t],),)) for t in teams]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        stock_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend),
        JaxEngagement(
            ["rifle"] * len(teams),
            inputs.engagement,
            reactions=inputs.reactions(teams, DEFEND),
            rate_scales=inputs.rate_scales(teams, DEFEND),
        ),
        rules,
    )
    batch = JaxBatch(sim, agents, seed=seed, rounds=3, time_limit=time_limit, hooks=hooks, ends_on_arrival=False)
    batch.run()
    return dumps({"rounds": batch.document()["rounds"], "rules": rules.document(batch)["rounds"]})


def test_a_round_with_stock_defenders_gives_the_same_bytes_twice() -> None:
    assert _play(MIDDLE) == _play(MIDDLE)


def test_two_fit_vectors_play_one_after_the_other_with_one_compile() -> None:
    _play(MIDDLE)
    before = loop_traces()
    other = [lo + (hi - lo) * 0.25 for _, lo, hi in FIT_PARAMETERS]
    assert _play(other) != _play(MIDDLE)
    assert loop_traces() == before


def test_a_map_of_the_same_shapes_reuses_the_loop_of_another_map_and_plays_as_with_its_own() -> None:
    # Different geometry, objectives and time limit; equal table shapes and team sizes.
    clear_loop_cache()
    alone = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    clear_loop_cache()
    first = _play(MIDDLE, time_limit=120.0)
    before = loop_traces()
    shared = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    assert loop_traces() == before
    assert shared == alone
    assert shared != first


def test_the_fit_vector_holds_one_engagement_correction_and_two_numbers_of_the_defenders() -> None:
    bounds = {name: (lo, hi) for name, lo, hi in FIT_PARAMETERS}
    assert bounds == {
        "engagement_correction": (0.5, 2.0),
        "defender_reaction": (0.1, 1.5),
        "defender_rate_scale": (0.2, 5.0),
    }


def test_the_attackers_play_the_puppets_reaction_and_the_default_route_spread_and_aggression_for_every_vector() -> None:
    low = fit_inputs([lo for _, lo, _ in FIT_PARAMETERS])
    high = fit_inputs([hi for _, _, hi in FIT_PARAMETERS])
    for inputs in (low, high):
        # The puppets' configured reaction time (`mapgen_puppet_reaction_time`, AimKnobs' default).
        assert inputs.attacker_reaction == inputs.attack.reaction == inputs.engagement.reaction_time == 0.3
        assert (inputs.attack.spread, inputs.attack.aggression) == (0.7, 0.6)


@pytest.mark.parametrize("correction", [0.5, 1.0, 2.0])
def test_the_engagement_correction_scales_every_kill_rate_and_leaves_the_half_distances(correction: float) -> None:
    vector = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]
    vector[0] = correction
    inputs = fit_inputs(vector)
    base = EngagementParams()
    assert inputs.engagement.base_rate == tuple((w, v * correction) for w, v in base.base_rate)
    assert inputs.engagement.half_distance == base.half_distance


def _shortcut_map(*, stock_bots: bool) -> SimMap:
    """The defenders spawn in area 1. The nav leads to area 3 through area 2; an inferred link goes there directly."""
    spots = {1: (0.0, 0.0), 2: (0.0, 600.0), 3: (600.0, 0.0), 4: (3000.0, 0.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 40, y - 40, 0), (x + 40, y - 40, 0), (x + 40, y + 40, 0), (x - 40, y + 40, 0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    lengths = {(1, 2): 600.0, (2, 3): 849.0, (3, 4): 2400.0}
    nav = [SimEdge(a, b, d, d / 220, "walk") for (s, t), d in lengths.items() for a, b in ((s, t), (t, s))]
    added = [SimEdge(a, b, 600.0, 600 / 220, "walk", stock_bots, True) for a, b in ((1, 3), (3, 1))]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (600.0, 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((3000.0, 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in spots}
    return with_rays_like_nav(
        SimMap("shortcut", ATTACK, areas, (*nav, *added), visibility_matrix(list(spots), sees), (stage,))
    )


@pytest.mark.parametrize("stock_bots", [False, True])
def test_a_stock_bot_walks_the_nav_way_round_and_never_an_inferred_link(stock_bots: bool) -> None:
    # The second case is the control: the same link opened to stock bots is the way they take.
    sim = _shortcut_map(stock_bots=stock_bots)
    agents = [AgentSpec(ATTACK, ((4,),)), *(AgentSpec(DEFEND, ((1,),)) for _ in range(3))]
    policies = stock_policies(sim, attackers=ATTACK, defenders=DEFEND)
    batch = JaxBatch(sim, agents, seed=3, rounds=4, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    steps = set()
    before = batch.area_ids[:, 1:]
    for _ in range(199):
        batch.step()
        now = batch.area_ids[:, 1:]
        steps |= set(zip(before.ravel().tolist(), now.ravel().tolist(), strict=True))
        before = now
    assert ((1, 3) in steps) is stock_bots
    assert ((1, 2) in steps and (2, 3) in steps) or stock_bots


def _cover_map() -> SimMap:
    """The defender spawns in area 1, in sight of the attacker in area 3. The one hiding spot is in area 2, 300 units
    the other way, where the attacker sees nobody. No way leads the attacker out of its area."""
    places, half = {2: -300.0, 1: 0.0, 3: 1000.0}, {2: 100.0, 1: 200.0, 3: 800.0}
    areas = tuple(
        SimArea(
            i,
            (x, 0.0, 0.0),
            0,
            ((x - half[i], -40, 0), (x + half[i], -40, 0), (x + half[i], 40, 0), (x - half[i], 40, 0)),
            None,
            hiding_spots=((x, 0.0, 0.0),) if i == 2 else (),
        )
        for i, x in places.items()
    )
    edges = [
        SimEdge(a, b, abs(places[a] - places[b]), abs(places[a] - places[b]) / RUN_SPEED, "walk")
        for a, b in ((1, 2), (2, 1), (1, 3))
    ]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,)),
        SimZone("a", ATTACK, ((places[3], 0.0, 0.0),), (3,)),
        SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)),
    )
    sees = {1: [2, 3], 2: [1], 3: [1]}
    return with_rays_like_nav(
        SimMap("cover", ATTACK, areas, tuple(edges), visibility_matrix(list(places), sees), (stage,))
    )


def test_a_scared_bot_arrives_at_a_free_spot_stays_there_and_leaves_once_it_is_calm() -> None:
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((1,),))]

    def walk(level: float) -> tuple[Any, Callable[[float, int], tuple[Any, Any]]]:
        """A round whose bot keeps this arousal, and a function that sets another one and plays on."""
        policies = stock_policies(_cover_map(), attackers=ATTACK, defenders=DEFEND)
        batch = JaxBatch(
            _cover_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(policies,), ends_on_arrival=False
        )
        batch.step()
        read = ("arousal", "aroused_at", "attacks", "scared")
        names = {n: f"state.{DEFEND}.{StockState._fields.index(n)}" for n in read}

        def play(arousal: float, ticks: int) -> tuple[Any, Any]:
            state = batch.hook_state[0]
            scared.clear()
            state[names["arousal"]] = np.full((1, 1), arousal, np.float32)
            state[names["aroused_at"]] = np.full((1, 1), np.inf, np.float32)
            state[names["attacks"]] = np.zeros((1, 1), bool)
            areas, places = [], []
            for _ in range(ticks):
                batch.step()
                areas.append(int(batch.area_ids[0, 1]))
                scared.append(bool(np.asarray(batch.hook_state[0][names["scared"]])[0, 0]))
                places.append(float(np.asarray(batch.positions)[0, 1, 0]))
            return np.asarray(areas), np.asarray(places)

        return play(level, 100), play

    scared: list[bool] = []
    (areas, places), play = walk(9.0)
    arrival, decides = int((areas == 2).argmax()), scared.index(True)
    # It stays where it is until its fight decides, within a second of the sight of its enemy.
    assert 0 < decides <= round(1.0 / TICK)
    # And then until its turn for a path, the first one after the round's start.
    turn = round(jaxstock.PATH_EVERY / TICK) - 1
    assert decides < turn
    assert (areas[:turn] == 1).all()
    # The border of the spot's area is 200 units away: about a second at a run.
    assert 0 < arrival - turn <= 15
    assert (areas[arrival:] == 2).all()
    # It goes on to the spot and stands there, for longer than the time of one way.
    assert np.abs(places[arrival + 5 :] + 300.0).max() < 48.0
    areas, places = play(9.0, int(jaxstock.COVER_FOR / TICK) + 20)
    assert (areas == 2).all()
    assert np.abs(places + 300.0).max() < 48.0
    areas, _ = play(0.0, 80)
    assert areas[-1] != 2
    # A calm bot doesn't go there.
    (areas, _), _ = walk(5.0)
    assert (areas != 2).all()


def _long_map() -> SimMap:
    """The one defender spawns 2,500 units from the objective, on a straight way."""
    places, half = {1: 0.0, 2: 1250.0, 3: 2500.0, 4: 3750.0}, 625
    areas = tuple(
        SimArea(
            i, (x, 0.0, 0.0), 0, ((x - half, -40, 0), (x + half, -40, 0), (x + half, 40, 0), (x - half, 40, 0)), None
        )
        for i, x in places.items()
    )
    edges = [
        SimEdge(a, b, abs(places[a] - places[b]), abs(places[a] - places[b]) / RUN_SPEED, "walk")
        for s, t in ((1, 2), (2, 3), (3, 4))
        for a, b in ((s, t), (t, s))
    ]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (places[3], 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((places[4], 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((places[1], 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in places}
    return with_rays_like_nav(
        SimMap("long", ATTACK, areas, tuple(edges), visibility_matrix(list(places), sees), (stage,))
    )


def test_a_stock_bot_sprints_on_past_1400_units_until_its_walk_sets_the_run_again() -> None:
    # An attacker in the zone calls the bot there.
    agents = [AgentSpec(ATTACK, ((3,),)), AgentSpec(DEFEND, ((1,),))]
    policies = stock_policies(_long_map(), attackers=ATTACK, defenders=DEFEND)
    batch = JaxBatch(_long_map(), agents, seed=3, rounds=1, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    places = []
    for _ in range(150):
        batch.step()
        places.append(float(np.asarray(batch.positions)[0, 1, 0]))
    speeds, left = np.diff(places) / TICK, 2500.0 - np.asarray(places[:-1])
    # The first decisions and the step across the change are neither.
    times = np.arange(1, 150) * TICK
    asks = left > HURRY_PATH
    ends = next(t for k in range(1, 20) if (t := (k - 0.618034) * RUN_AGAIN) > times[asks][-1] + 0.5)
    fast, slow = (times > 0.6) & (times < ends - 0.2), (times > ends + 0.6) & (left > 30.0)
    assert (fast & ~asks).sum() > 3
    assert slow.sum() > 10
    np.testing.assert_allclose(speeds[fast], SPRINT_SPEED, rtol=1e-3)
    np.testing.assert_allclose(speeds[slow], RUN_SPEED, rtol=1e-3)


# Two times with no moment between them at which a walk sets the run again, for any of the three bots.
def _calm_pair() -> tuple[float, float]:
    def slot(t: float) -> list[int]:
        return [int(np.floor(t / RUN_AGAIN + p * 0.618034)) for p in DEFENDERS]

    return next((t, t + 0.3) for k in range(500) if slot((t := QUIET + k / 10) - 0.05) == slot(t + 0.35))


def _on_the_way(mode: int, area: int, *, sprints: bool, nav: int = 2, **facts: Any) -> tuple[bool, bool]:
    """Whether the first bot, on its way to `area`, sprints at the next decision, and whether it keeps the sprint."""
    before, now = _calm_pair()
    now = facts.pop("now", now)
    bots = _Bots(_hold_map(zone=(1, 5), hidden=facts.pop("hidden", None)), nav=(nav, 3, 4))
    bots.call(before, counterattack=facts.get("counterattack", False))
    bots.state = bots.state._replace(
        mode=jnp.full(3, mode, jnp.int32), area=jnp.full(3, area, jnp.int32), sprints=jnp.full(3, sprints)
    )
    bots.forget_places()
    if mode == LOOK:
        bots.list_places((area, jaxstock.SHOT_RANK, now + 9.0))
    orders = bots.call(now, **facts)
    return float(orders.hurry_over[0]) == 0.0, bool(bots.state.sprints[0])


def test_a_sprint_goes_on_until_something_ends_it() -> None:
    assert CENTRES[2] - CENTRES[1] < HURRY_OVER
    # Nothing asks for a sprint 1000 units from the goal: each task only goes on with one.
    for mode in (GUARD, LOOK):
        assert _on_the_way(mode, 1, sprints=True) == (True, True)
        assert _on_the_way(mode, 1, sprints=False) == (False, False)
    # An enemy it recognises, and a reload.
    seen: dict[str, Any] = {"attacker": 4, "seen_by": (0,), "open_line": True, "ahead": True}
    assert _on_the_way(GUARD, 1, sprints=True, **seen)[0] is False
    assert _on_the_way(GUARD, 1, sprints=True, rounds=20.0, reloading=True) == (False, False)
    # The crouch at a hiding spot of the point, but not a guard's place.
    assert _on_the_way(RETAKE, 2, sprints=True, counterattack=True) == (False, False)
    assert _on_the_way(GUARD, 2, sprints=True)[1] is True


def test_a_walk_to_a_place_to_look_at_sets_the_run_again_and_a_guards_walk_does_not() -> None:
    before, _ = _calm_pair()
    later = before + RUN_AGAIN
    assert _on_the_way(LOOK, 1, sprints=True, now=later) == (False, False)
    assert _on_the_way(GUARD, 1, sprints=True, now=later) == (True, True)
    # A new walk begins with a run.
    bots = _Bots(_hold_map())
    bots.state = bots.state._replace(sprints=jnp.ones(3, jnp.bool_))
    bots.call(QUIET, counterattack=True)
    assert bots.mode == [RETAKE] * 3
    assert [bool(s) for s in bots.state.sprints] == [False, True, True]


def test_a_climb_or_a_jump_over_a_gap_ends_a_sprint() -> None:
    for mode in (GUARD, LOOK):
        assert _on_the_way(mode, 1, sprints=True, leaps=True) == (False, False)
    # Unless the bot still asks for it.
    assert _on_the_way(LOOK, 1, sprints=True, leaps=True, path_left=HURRY_PATH + 1) == (True, True)


def test_the_batch_tells_a_stock_bot_that_its_walk_goes_on_with_a_jump() -> None:
    sim = _shortcut_map(stock_bots=True)
    jumps = tuple(replace(e, kind="jump") if (e.source, e.target) == (2, 3) else e for e in sim.edges)
    links = jump_edges(replace(sim, edges=jumps))
    edge = np.array([[0, 2, -1, -1]])  # the walk of row 0: from the first area by edge 0, from the second by edge 2
    assert links.nonzero()[0].tolist() == [2]
    order = {area.id: i for i, area in enumerate(sim.areas)}
    source = jnp.asarray([order[e.source] for e in sim.edges])
    batch: Any = SimpleNamespace(
        _jump=jnp.asarray(links),
        _source=source,
        # Each area is one of the game's, so a bot counts as in its own.
        _leaves=source,
        _under=jnp.arange(len(sim.areas)),
        next_edge=lambda walk, area: jnp.asarray(edge)[walk, area],
    )
    batch.walk_edge = lambda *args: JaxBatch.walk_edge(batch, *args)
    core = {"walk": jnp.asarray([0, 0, 0, -1]), "area_index": jnp.asarray([0, 1, 2, 1])}
    assert JaxPolicies._leaps(batch, core).tolist() == [False, True, False, False]
    # A path of its own that leaves the second area by another edge has no jump there.
    (back,) = (i for i, e in enumerate(sim.edges) if (e.source, e.target) == (2, 1))
    core["path_edges"] = jnp.asarray([[-1, -1], [-1, back], [-1, -1], [-1, -1]])
    assert not JaxPolicies._leaps(batch, core).any()


def _low(mode: int, *, later: bool = True, low: int = 0, arousal: float = 0.0, **facts: Any) -> tuple[int, int]:
    """The stance of the first bot on its way to area 1, at a moment when a walk sets its posture again (`later`) or
    before one, and the low posture it keeps."""
    before, now = _calm_pair()
    bots = _Bots(_hold_map(zone=(1, 5)), recognise=0.0)
    bots.call(before)
    bots.state = bots.state._replace(
        mode=jnp.full(3, mode, jnp.int32),
        area=jnp.full(3, 1, jnp.int32),
        low=jnp.full(3, low, jnp.int8),
        arousal=jnp.full(3, arousal, jnp.float32),
    )
    bots.forget_places()
    if mode == LOOK:
        bots.list_places((1, jaxstock.SHOT_RANK, now + 9.0))
    at = before + RUN_AGAIN if later else now
    orders = bots.begins(at, **facts)[1] if "seen_by" in facts else bots.call(at, **facts)
    return int(orders.stance[0]), int(bots.state.low[0])


def test_an_excited_bot_goes_crouched_or_prone_to_a_place_that_it_investigates() -> None:
    crouch, prone = STANCES.index("crouch"), STANCES.index("prone")
    # The game takes the whole part of the level.
    steps = ((LOW_OVER + 0.9, 0), (LOW_OVER + 1.0, crouch), (PRONE_FROM - 0.1, crouch), (PRONE_FROM, prone))
    for arousal, stance in steps:
        assert _low(LOOK, arousal=arousal) == (stance, stance)
        # A guard's walk is no such walk, and nothing changes between two of these moments.
        assert _low(GUARD, arousal=arousal) == (0, 0)
        assert _low(LOOK, arousal=arousal, later=False) == (0, 0)
    assert _low(LOOK, suppression=40.0) == (crouch, crouch)
    # One that asks for a sprint does so.
    assert _low(LOOK, arousal=6.0, path_left=HURRY_PATH + 1) == (0, 0)


def test_a_low_posture_stays_until_something_else_sets_one() -> None:
    crouch = STANCES.index("crouch")
    assert _low(LOOK, low=crouch, later=False) == (crouch, crouch)
    assert _low(GUARD, low=crouch) == (crouch, crouch)
    # The bot has calmed down, and its walk sets the run again.
    assert _low(LOOK, low=crouch) == (0, 0)
    assert _low(LOOK, low=crouch, later=False, leaps=True) == (0, 0)
    # An attack on an enemy it recognised takes its own posture.
    assert _low(LOOK, low=crouch, later=False, attacker=4, seen_by=(0,))[1] == 0


def _sights(
    moved: float = 0.0, start: float = 0.0, sprints: bool = False, asked: float = -np.inf, **sight: Any
) -> tuple[list[int], list[float]]:
    """The low posture of each bot, 1000 units or more from an enemy it recognises at once, and for how long."""
    bots = _Bots(_hold_map(), nav=(2, 2, 2), recognise=0.0)
    bots.call(QUIET, attacker=3, moved=start)
    bots.state = bots.state._replace(sprints=jnp.full(3, sprints), silhouette_at=jnp.full(3, asked, jnp.float32))
    for step in range(15):
        # The enemy moves on and the bots sprint on until they attack.
        now = QUIET + 0.5 + step / 10
        at = start + (moved - start) * (now - QUIET) / 0.5
        orders = bots.call(now, attacker=3, moved=at, seen_by=(0, 1, 2), **sight)
        if bool(bots.state.attacks.all()):
            break
        bots.state = bots.state._replace(sprints=jnp.full(3, sprints))
    held = np.asarray(bots.state.low_until)
    low = [int(v) for v in np.where(np.isfinite(held), np.asarray(bots.state.low), 0)]
    if any(low):
        assert orders.stance.tolist() == low
        # No attack replaces it before its time is over.
        assert bots.call(now + 4.9, attacker=3, seen_by=(0, 1, 2), **sight).stance.tolist() == low
        assert bots.call(now + 10.1, attacker=3, seen_by=(0, 1, 2), **sight) is not None
        assert np.isneginf(np.asarray(bots.state.low_until)).all()
    return low, [float(v) for v in held - now]


def test_a_bot_goes_down_for_a_still_enemy_in_the_dark_that_it_sees_from_the_light() -> None:
    assert CENTRES[3] - CENTRES[2] < SILHOUETTE_CLOSE
    dark: dict[str, Any] = {"light": LIGHT_MEDIUM + 0.1, "target_light": LIGHT_LOW - 0.1}
    low, seconds = _sights(**dark)
    drawn = np.asarray(jaxstock.idle_draw(jnp.asarray(DEFENDERS), jnp.float32(QUIET + 0.5), 1.0)) > DARK_PRONE_OVER
    assert low == [STANCES.index("prone") if p else STANCES.index("crouch") for p in drawn]
    for p, s in zip(drawn, seconds, strict=True):
        least, most = DARK_PRONE if p else DARK_CROUCH
        assert least - 1e-3 <= s <= most + 1e-3
    # Every other silhouette, a bot that sprints, and one that asked a moment ago.
    nothing = [0, 0, 0]
    assert _sights(light=LIGHT_MEDIUM - 0.1, target_light=LIGHT_LOW - 0.1)[0] == nothing
    assert _sights(light=1.0, target_light=LIGHT_LOW + 0.1)[0] == nothing
    assert _sights(moved=0.5 * STILL_SPEED + 5.0, **dark)[0] == nothing
    beyond = SILHOUETTE_CLOSE - 990.0
    assert _sights(start=beyond, moved=beyond, **dark)[0] == nothing
    assert _sights(sprints=True, **dark)[0] == nothing
    assert _sights(asked=QUIET + SILHOUETTE_EVERY, **dark)[0] == nothing


def test_a_bot_that_investigates_begins_to_sprint_by_the_length_of_its_path() -> None:
    for path, sprints in ((HURRY_PATH + 1, True), (HURRY_PATH - 1, False)):
        assert _on_the_way(LOOK, 1, sprints=False, path_left=path) == (sprints, sprints)
        # A guard goes by the straight line alone.
        assert _on_the_way(GUARD, 1, sprints=False, path_left=path) == (False, False)
    # 2000 units in a straight line are enough, unless the path says that it is there.
    assert _on_the_way(LOOK, 1, sprints=False, nav=3, path_left=CALM_PATH + 1) == (True, True)
    assert _on_the_way(LOOK, 1, sprints=False, nav=3, path_left=CALM_PATH - 1) == (False, False)


def test_a_bot_that_retakes_the_point_sprints_until_it_sees_its_hiding_spot() -> None:
    assert _on_the_way(RETAKE, 1, sprints=False, counterattack=True) == (False, False)
    assert _on_the_way(RETAKE, 1, sprints=False, counterattack=True, hidden=(1, 2)) == (True, True)


def test_a_bot_that_chases_an_enemy_sprints_from_1400_units() -> None:
    for nav, sprints in ((2, False), (3, True)):
        bots = _Bots(_hold_map(), nav=(nav, 3, 4))
        bots.begins(QUIET, attacker=1, seen_by=(0,))
        bots.call(QUIET + 1.5, attacker=1, seen_by=(0,))
        orders = bots.call(QUIET + 1.5 + CHASE_AFTER, attacker=1)
        assert bots.mode[0] == COMBAT
        assert int(orders.move_area[0]) == 1
        assert (float(orders.hurry_over[0]) == 0.0) is sprints


def test_a_bot_that_sees_an_attacker_does_not_sprint() -> None:
    orders = _Bots(_hold_map()).call(QUIET, seen_by=(2,))
    assert float(orders.hurry_over[2]) == np.inf


def test_the_sprint_goes_by_the_numbers_read_from_the_server_library() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    (read,) = (r["expected"] for r in golden["static_reads"] if r["name"] == "move.stock_hurry")
    assert read == {
        "straight": HURRY_OVER,
        "investigate_path": HURRY_PATH,
        "investigate_calm": CALM_PATH,
        "run_again_ticks": RUN_AGAIN * 64,
    }


def test_the_low_postures_go_by_the_numbers_read_from_the_server_library() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    (read,) = (r["expected"] for r in golden["static_reads"] if r["name"] == "stock_bot.low_posture")
    assert read == {
        "crouch_above_arousal": LOW_OVER,
        "prone_from_arousal": PRONE_FROM,
        "silhouette_every": SILHOUETTE_EVERY,
        "silhouette_close": SILHOUETTE_CLOSE,
        "light_low": LIGHT_LOW,
        "light_medium": LIGHT_MEDIUM,
        "still_speed": STILL_SPEED,
        "dark_prone_over": DARK_PRONE_OVER,
        "dark_prone_seconds": list(DARK_PRONE),
        "dark_crouch_seconds": list(DARK_CROUCH),
    }


def test_the_walk_table_gives_the_length_of_each_walk() -> None:
    # Edges 0: 1 -> 0, 1: 2 -> 1, 2: 3 -> 2, 3: 0 -> 1. Area 4 has no walk.
    first = np.array([[-1, 0, 1, 2, -1], [3, -1, 1, 2, -1]])
    target, distance = np.array([0, 1, 2, 1]), np.array([10.0, 20.0, 30.0, 40.0])
    assert walk_units(first, target, distance).tolist() == [[0, 10, 30, 60, 0], [40, 0, 20, 50, 0]]
    assert walk_units(np.full((1, 2), -1), np.array([], int), np.array([])).tolist() == [[0, 0]]


def _rocket_run(
    *,
    apart: float = 0.0,
    distance: float = 2000.0,
    rockets: int = 1,
    unseen_from: float = np.inf,
    back_from: float = np.inf,
    look: float = 0.1,
    since: float = 60.0,
    seconds: float = 8.0,
    mate: tuple[float, float] | None = None,
    aside_from: float = np.inf,
    suppresses: float = np.nan,
    places: list[float] | None = None,
    settings: SettingsChoice | StockParams = "default",
    home: tuple[int, ...] = (),
    aims: list[tuple[float, ...]] | None = None,
) -> tuple[list[tuple[float, int]], list[tuple[float, bool, int]]]:
    """One stock defender with an RPG-7 at x = 0 and two attackers, the first at `distance` and in sight until
    `unseen_from` and again from `back_from`, the second `apart` units behind it. `since` is how long all are in
    the game when it first sees one.
    `look` is when it first looks for a target after that.
    `mate` is where a teammate without a launcher stands, until it steps 100 units aside at `aside_from`.
    `suppresses` is the hip-fire range of its gun, and `places` gets the times at which that gun fires at the place of
    a lost enemy. The agents of `home` stand in the spawn zone of their team.
    `aims` gets the points its rockets go at.
    The times of its rockets with the area each is for, and per decision the time, the gun's trigger and the area it
    moves to."""
    fn = jax.jit(stock_defenders(stock_tables(_hold_map())))
    state, params, key = (
        stock_state(2, 4),
        stock_params(settings) if isinstance(settings, str) else settings,
        jax.random.key(0),
    )
    team = jnp.asarray([0, 3], jnp.int32)
    state = state._replace(think_at=jnp.full(2, since + look, jnp.float32))
    # The teammate is out of the game when no place is given for it.
    alive = np.array([True, True, True, mate is not None])
    stands = (-300.0, 0.0) if mate is None else mate
    shots, gun, held = [], [], rockets
    for tick in range(round((since + seconds) * 10) + 1):
        now = tick / 10 - since
        seen = np.zeros((2, 4), bool)
        seen[0, 1] = 0.0 <= now < unseen_from or now >= back_from
        aside = 100.0 if now >= aside_from else 0.0
        positions = np.array(
            [[0.0, 0, 0], [distance, 0, 0], [distance + apart, 0, 0], [stands[0], stands[1] + aside, 0]], np.float32
        )
        facts = StockFacts(
            agent_alive=jnp.asarray(alive),
            agent_home=jnp.asarray([agent in home for agent in range(4)]),
            agent_eyes=jnp.asarray(positions + np.array([0.0, 0.0, 64.0], np.float32)),
            agent_area=jnp.asarray([1, 3, 4, 1], jnp.int32),
            health=jnp.full(2, 100.0),
            shot_time=jnp.full(4, -jnp.inf),
            shot_target=jnp.full(4, -1, jnp.int32),
            gun_range=jnp.full(4, 2400.0),
            gun_silenced=jnp.zeros(4, bool),
            sees_teammate=jnp.zeros((2, 2), bool),
            agent_light=jnp.ones(4),
            agent_stance=jnp.zeros(4, jnp.int32),
            agent_body=jnp.full(4, jnp.nan),
            lit_time=jnp.full(2, -1.0),
            lit_user=jnp.full(2, -1, jnp.int32),
            kit_class=jnp.full(2, -1, jnp.int32),
            agent_ahead=jnp.asarray(seen),
            agent_open=jnp.asarray(seen),
            gun_suppresses=jnp.full(4, suppresses, jnp.float32),
            danger_seen=jnp.zeros((2, 4 * DANGERS), bool),
            danger_away=jnp.full((2, 4 * DANGERS), jnp.inf),
        )
        obs = TeamObservations(
            time=jnp.float32(tick / 10),
            players=team,
            active=jnp.bool_(True),
            alive=jnp.asarray(alive[[0, 3]]),
            positions=jnp.asarray(positions),
            nav_area=jnp.ones(2, jnp.int32),
            enemies=jnp.asarray(seen),
            squared_distance=agent_squared_distances(jnp.asarray(positions))[team],
            objective_index=jnp.int32(0),
            counterattack=jnp.bool_(False),
            explosives=jnp.asarray([[0, 0, held, 0, 0], [0] * 5], jnp.int32),
            stock=facts,
        )
        orders, state = fn(obs, state, params, jax.random.fold_in(key, tick))
        if int(orders.throw_kind[0]) == LAUNCHER:
            shots.append((round(now, 1), int(orders.throw_area[0])))
            if aims is not None:
                aims.append(tuple(float(x) for x in orders.throw_at[0]))
            held -= 1
        if places is not None and not np.isnan(orders.suppress_at[0, 0]):
            places.append(round(now, 1))
        gun.append((round(now, 1), bool(orders.fire[0]), int(orders.move_area[0])))
    return shots, gun


def test_a_stock_bot_fires_its_rocket_at_a_group_far_away() -> None:
    shots, gun = _rocket_run()
    up, away = jaxstock._rocket_times()
    assert len(shots) == 1
    when, area = shots[0]
    # It takes the launcher out as it looks for a target, and fires at the first decision after that.
    assert 0.1 + up - 0.01 <= when <= 0.1 + up + 0.11
    assert area == 3
    # It stands and fires no gun until its gun is back in its hands, and then it fires that.
    assert not any(fires or area != 1 for now, fires, area in gun if 0.1 <= now < when + away - 0.05)
    assert any(fires for now, fires, _ in gun if now >= when + away)


@pytest.mark.parametrize(
    "case",
    [
        {"apart": STOCK_SETTINGS["rocket_radius"][0] + 1.0},
        {"distance": jaxstock.ROCKET_NEAREST},
        {"rockets": 0},
        {"since": 5.0},
        {"unseen_from": 0.3},
    ],
    ids=["one enemy alone", "too near", "no launcher", "just spawned", "out of sight again"],
)
def test_a_stock_bot_keeps_its_rocket(case: dict[str, Any]) -> None:
    assert _rocket_run(**case)[0] == []


def test_a_rocket_goes_at_the_middle_of_the_group() -> None:
    aims: list[tuple[float, ...]] = []
    _rocket_run(apart=400.0, aims=aims)
    assert [aim[:3] for aim in aims] == [pytest.approx((2200.0, 0.0, 36.0))]


def test_enemies_in_their_own_spawn_zone_are_no_group_for_a_rocket() -> None:
    assert _rocket_run(home=(1, 2))[0] == []
    # One of the two at home leaves a group of one.
    assert _rocket_run(home=(2,))[0] == []
    assert len(_rocket_run(home=(0, 3))[0]) == 1


def test_a_stock_bot_of_the_owners_server_takes_one_enemy_for_a_group() -> None:
    # A group is 2 by the game's default and 1 in the server's checkpoint cfg; a bot that wants 5 keeps its rocket.
    assert STOCK_SETTINGS["rocket_cluster"][1] == 1
    assert len(_rocket_run(settings="server")[0]) == 1
    assert _rocket_run(settings=stock_params("default", rocket_cluster=5.0))[0] == []


def test_no_setting_lets_a_stock_bot_fire_a_rocket_nearer_than_1200_units() -> None:
    # The respawn plugin's layer asks for 256 units only, and a longer distance than the game's own counts.
    for distance, asked, rockets in ((1100.0, 256.0, 0), (1300.0, 256.0, 1), (1300.0, 1500.0, 0)):
        settings = stock_params("default", rocket_from=asked)
        assert len(_rocket_run(distance=distance, settings=settings)[0]) == rockets


def test_a_stock_bot_fires_once_the_group_has_been_in_the_game_long_enough() -> None:
    shots, _ = _rocket_run(since=jaxstock.ROCKET_GRACE - 3.0)
    assert len(shots) == 1
    assert shots[0][0] >= 3.0 + jaxstock._rocket_times()[0]


def test_a_stock_bot_fires_its_rocket_past_a_teammate_in_the_way() -> None:
    # The game asks for nobody in the line of a rocket (`CINSBotFireRPG::Update`), as it does for a bullet.
    assert len(_rocket_run(mate=(600.0, 0.0))[0]) == 1


def test_a_stock_bot_gives_a_rocket_up_as_the_place_goes_out_of_sight() -> None:
    run: dict[str, Any] = {"unseen_from": 0.4, "seconds": 3.0}
    # The enemy comes back within the 4 s of the longest try, but the next one begins no sooner than 3 s after this.
    assert _rocket_run(back_from=1.5, **run)[0] == []
    # Out of sight only while the launcher comes out: the bot asks half a second after it began.
    assert len(_rocket_run(back_from=0.5, **run)[0]) == 1


def test_a_stock_bot_with_the_launcher_in_its_hands_fires_at_no_lost_enemys_place() -> None:
    # It lost its enemy half a second into the try, which ends, and puts the launcher away while a gun would fire.
    run: dict[str, Any] = {"look": 1.2, "unseen_from": 1.5, "suppresses": 480.0, "seconds": 3.4}
    with_gun: list[float] = []
    _rocket_run(rockets=0, places=with_gun, **run)
    assert 1.5 < with_gun[0] <= 2.0
    with_launcher: list[float] = []
    assert _rocket_run(places=with_launcher, **run)[0] == []
    _, away = jaxstock._rocket_times()
    assert not [now for now in with_launcher if now < 1.7 + away - 0.05]
