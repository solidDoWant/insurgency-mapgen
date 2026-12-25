"""Knowledge, hearing, sensing, recall, and perception helpers for `Level1Env`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import grenadeperception as grenades
from mapgen.sim import (
    habits,
    level1areas,
    level1guns,
    level1hearing,
    level1held,
    level1hints,
    level1known,
    level1memory,
    level1recall,
    level1reports,
    level1senses,
    level1sight,
    level2held,
    stepperception,
    thrown,
)
from mapgen.sim._level1env_types import (
    EVENT_FIELDS,
    FEED_TICKS,
    FIRE_SLOTS,
    HIT_QUARTER,
    LEARNER_TEAM,
    MARK_SECONDS,
    OPPONENT_TEAM,
    TEAMMATE_FIELDS,
    Knowledge,
    Level1EnvError,
    MapKnowledge,
    Memory,
    OwnState,
    Perception,
    TeamChannels,
    TeamTruth,
    _class_index,
    _peek_or,
    _slow_errors,
)
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.breakage import break_range
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    BUNDLE,
    C4,
    FIRE,
    FIRE_KINDS,
    INCENDIARY,
)
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.fireperception import RECENT_SECONDS, SEEN_KINDS, hearing_range
from mapgen.sim.jaxbatch import (
    as_held,
    peek,
)
from mapgen.sim.jaxexplosives import CACHE_MIDDLE, JaxExplosives
from mapgen.sim.jaxsightmemory import NEVER
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, area_grid, kit_rounds
from mapgen.sim.launchers import load_table
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level1charges import CHARGE_KIT
from mapgen.sim.level1contract import AREA_COLUMNS, OWN_RESERVED, TEAM_RESERVED, reserved_columns
from mapgen.sim.level1glances import wrong_guns
from mapgen.sim.level1mates import map_shows
from mapgen.sim.level1order import (
    WAYPOINTS,
)
from mapgen.sim.level1own import LEVEL0_OWN_FIELDS
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.sight import (
    DEFAULT_COVER,
)
from mapgen.sim.simdevice import to_device
from mapgen.sim.stepperception import StepBuffers
from mapgen.sim.voiceperception import VOICE_DB, death_range

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env


def env_knowledge(self: Level1Env, team: int = LEARNER_TEAM) -> Knowledge:
    """What the players of `team` know now: the one place that reads the world for their observation."""
    batch, state = self.batch, self.batch.state
    players = self._players if team == LEARNER_TEAM else np.flatnonzero(batch.team == OPPONENT_TEAM)
    own = batch.hook_state[0]
    rounds = self.config.rounds
    opponents = batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
    ammo = np.zeros((rounds, len(players)), np.float32)
    magazines = np.zeros((rounds, len(players)), np.float32)
    if self.config.combat:
        gun = batch.hook_state[batch.hooks.index(self._engagement)]
        ammo = peek(gun, "gun_estimate")[:, players].astype(np.float32)
        magazines = self.spare_loads(team)
    alive = peek(state, "alive")[:, players]
    position = peek(state, "positions")[:, players]
    count = len(players)
    ally = np.broadcast_to(~np.eye(count, dtype=bool), (rounds, count, count))
    remembered = self._remembered(team)
    orders, ahead = None, None
    if self.config.contract:
        inside = self._cache_row[peek(state, "area_index")[:, players]]
        orders = self._held_now(team)
        ahead = level1held.waypoints_ahead(self._area_tables_of_map, orders, position, inside)
    rows = self._area_rows(players, alive, remembered, orders, ahead)
    heads = self._heads_reading(team, players, rows, position) if self.config.heads else {}
    mapped: dict[str, Any] = {}
    if self.config.heads:
        # The fire mask reads the round in play, so it is there with the heads on.
        in_play = ~peek(batch.state, "round_over")[:, None] & np.ones(position.shape[:2], bool)
        mapped = {"round_in_play": to_device(in_play)}
    if self.config.level0_state and team in self._tracks:
        level0 = self._own_level0(team)
        heads.update({n: getattr(level0, n) for n in LEVEL0_OWN_FIELDS})
        mapped = {"round_in_play": level0.round_in_play, "in_weapon_lower_zone": level0.in_weapon_lower_zone}
    reserved = {n: to_device(v) for n, v in reserved_columns(rounds, count).items()} if self.config.contract else {}
    if self.config.contract:
        reserved.update(self._ally_report_reading(team))
        reserved.update(self._ally_plan_reading(team, position, remembered))
    body = self._body_reading(team)
    fire = self._fire_reading(team) if self.config.fire_rows else {}
    items = dict(self._item_reading(team, position)) if self.config.contract else {}
    item_sight = {"item_in_sight": items.pop("item_in_sight")} if items else {}
    own_flames = {"own_flames": fire.pop("own_flames")} if fire else {}
    if own_flames:
        under = as_held(batch.state, "under_water")
        own_flames["own_air_used"] = level1senses.air_used(under, self._recall_seats[team].players)
        share = as_held(batch.state, "restricted") if "restricted" in batch.state else jnp.zeros_like(under)
        own_flames["own_restricted"] = share[:, self._recall_seats[team].players]
    return Knowledge(
        own=OwnState(
            alive=to_device(alive),
            area=to_device(batch.area_ids[:, players].astype(np.int32)),
            position=to_device(position),
            goal_kind=to_device(peek(own, f"state.{team}.0")),
            goal_area=to_device(peek(own, f"state.{team}.1")),
            ammo=to_device(ammo),
            magazines=to_device(magazines),
            knobs=to_device(self.episode.knob_matrix(len(self.batch.team))[players]),
            health=body["health"],
            health_age=body["health_age"],
            **heads,
            **self._own_guns(players),
            **self._own_armour(players),
            own_protected=jnp.asarray(
                _peek_or(batch.state, "protected", np.zeros_like(peek(batch.state, "alive")))[:, players]
            ),
            own_suppression=(
                jnp.asarray(peek(batch.state, "suppression")[:, players]) if "suppression" in batch.state else None
            ),
            **own_flames,
            **({"own_deaf": body["own_deaf"]} if self.config.live_grenades else {}),
            **{n: reserved[n] for n in OWN_RESERVED if n in reserved} | self._resupply_reading(players),
            **(
                level1held.order_rows(self._area_tables_of_map, orders, position, ahead, int(batch.tick))
                if orders is not None
                else {}
            ),
        ),
        perception=Perception(
            enemy_in_sight=remembered["enemy_in_sight"],
            ally_in_sight=remembered["ally_in_sight"],
            **self._heard_fire(team),
            **self._seen_fire(team, position),
            hit_direction=body["hit_direction"],
            hit_ago=body["hit_ago"],
            **(self._grenade_reading(players) if self.config.live_grenades else {}),
            **(self._heard_steps(team, players) if self.config.footsteps else {}),
            **fire,
            **item_sight,
        ),
        memory=Memory(
            enemy_position=remembered["enemy_position"],
            enemy_seen_ago=remembered["enemy_seen_ago"],
            enemy_known=remembered["enemy_known"],
            enemy_uncertainty=remembered.get("enemy_uncertainty"),
            area_features=rows["area_features"],
            **{n: remembered[n] for n in EVENT_FIELDS},
            enemy_gun=remembered.get("enemy_gun"),
            enemy_armour=remembered.get("enemy_armour"),
            **items,
        ),
        team=TeamChannels(
            objective_status=jnp.zeros(rounds, jnp.int32),
            capture_progress=jnp.zeros(rounds, jnp.float32),
            ally_alive=to_device(np.broadcast_to(alive[:, None, :], ally.shape) & ally),
            **{n: remembered[n] for n in TEAMMATE_FIELDS},
            **(self._count_reading(team, alive, remembered["fed_alive"]) if self.config.team_counts else {}),
            **({"ally_saw_grenade": remembered["ally_saw_grenade"]} if self.config.live_grenades else {}),
            **{n: reserved[n] for n in TEAM_RESERVED if n in reserved},
            **({"cache_stands": jnp.asarray(self.cache_stands())} if self.config.heads else {}),
        ),
        map=MapKnowledge(
            time=jnp.full(rounds, self.time, jnp.float32),
            time_left=jnp.asarray(np.maximum(self.clock - self.time, 0.0), jnp.float32),
            settings=to_device(self.settings_vector()),
            ally_mask=to_device(ally),
            area_mask=rows["area_mask"],
            **mapped,
            **(self._cache_reading(players, position) if self.config.heads else {}),
        ),
        area_ids=rows["area_ids"],
        team_truth=self._team_truth(players, opponents) if self.config.team_critic else None,
        round_left=jnp.full(rounds, max(self.config.episode_seconds - self.time, 0.0), jnp.float32),
        **(self._skill_reading(team, remembered["order"]) if self.config.heads else {}),
    )


def env__heads_reading(
    self: Level1Env, team: int, players: np.ndarray[Any, Any], rows: dict[str, Any], position: np.ndarray[Any, Any]
) -> dict[str, Any]:
    """What the masks of the heads need of `players`, whose area rows are `rows` (see `OwnState`)."""
    heads: dict[str, Any] = {
        "explosives_held": to_device(self._held_input(team)),
        "magazine_capacity": to_device(self.magazine_capacity(team)),
        "area_offset": self._area_offset(players, rows, position),
    }
    if self.config.contract:
        heads.update(self.gun_choices(team))
    if self.explosives.c4:
        heads.update(self.charge_choices(team, np.asarray(rows["area_ids"])))
    if self.explosives.fire:
        heads["molotov_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), FIRE)
        heads["incendiary_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), INCENDIARY)
    if self.explosives.frag:
        heads["bundle_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), BUNDLE)
    return heads


def env__stage_cache(self: Level1Env) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The weapon cache of the stage each round plays: its middle (R x 3) and its nav area (R, -1 without a
    cache)."""
    rounds = self.config.rounds
    if self._outer is None:
        found, stage = [self._cache], np.zeros(rounds, np.int64)
    else:
        objectives = [stage.objective for stage in self.sim_map.stages]
        # After the last stage there is none.
        found = [o if o is not None and o.kind == "cache" else None for o in objectives] + [None]
        stage = np.clip(peek(self.batch.state, "stage"), 0, len(objectives))
    middles = np.asarray([(0.0, 0.0, 0.0) if c is None else c.position for c in found], np.float32)
    middles[:, 2] += CACHE_MIDDLE
    areas = np.asarray([-1 if c is None else c.nav_areas[0] for c in found], np.int32)
    return middles[stage], areas[stage]


def env_cache_stands(self: Level1Env) -> np.ndarray[Any, Any]:
    """R: the stage has a weapon cache and it is not destroyed."""
    stands = self._stage_cache()[1] >= 0
    if self._cache_health is None:
        return stands
    left = np.asarray(self.batch.hook_state[self.batch.hooks.index(self._cache_health)]["left"])
    return stands & (left > 0.0)


def env__cache_reading(
    self: Level1Env, players: np.ndarray[Any, Any], position: np.ndarray[Any, Any]
) -> dict[str, Any]:
    """Where the cache is for each of `players`, and whether a throw from its area reaches it. The HUD marks the
    objective for every player from the start of the stage."""
    middle, area = self._stage_cache()
    has = area[:, None] >= 0
    inside = peek(self.batch.state, "area_index")[:, players]
    throws, reaches = self._throws_reach(), np.zeros(inside.shape, bool)
    if throws is not None and has.any():
        target = np.asarray([self._area_row.get(int(a), 0) for a in area])[:, None, None]
        reaches = has & np.asarray(level1areas.throw_reaches(throws, inside[..., None], target))[..., 0]
    return {
        "cache_position": to_device(np.where(has[..., None], middle[:, None] - position, 0.0).astype(np.float32)),
        "cache_area": jnp.asarray(area, jnp.int32),
        "cache_reach": to_device(reaches),
    }


def env__team_truth(self: Level1Env, players: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> TeamTruth:
    """The true alive, health and position of `players` followed by the `opponents`."""
    state = self.batch.state
    order = np.concatenate([players, np.flatnonzero(opponents)])
    alive = peek(state, "alive")[:, order]
    health = np.where(alive, np.clip(peek(state, "health")[:, order], 0.0, 100.0), 0.0)
    return TeamTruth(
        to_device(alive),
        to_device(health.astype(np.float32)),
        to_device(peek(state, "positions")[:, order].astype(np.float32)),
    )


def env__setup_reports(self: Level1Env, limit: float) -> None:
    """The state of each team's `kit` reports (`level1reports`), and the rules its sends follow, for a play of at
    most `limit` seconds."""
    config, teams = self.config, np.asarray(self.batch.team)
    calls = math.ceil(limit / (self._ticks * TICK)) + 8
    counted = "explosive_count" in self.batch.state
    kinds = as_held(self.batch.state, "explosive_count").shape[-1] if counted else len(EXPLOSIVE_KINDS)
    worn = None if self.kits is not None else self.worn_armour()
    armour = np.full(len(self._weapons), ARMOUR_CLASSES.index("none")) if worn is None else np.asarray(worn)
    guns = np.asarray([_class_index(w) for w in self._weapons], np.int32)
    self._report_rules = {}
    for side, team in enumerate((LEARNER_TEAM, OPPONENT_TEAM)):
        players = np.flatnonzero(teams == team)
        self.remembers.update(
            level1reports.setup(
                config.rounds,
                team,
                players.size,
                seed=self.seed,
                side=side,
                drop=config.report_drop,
                calls=calls,
                kinds=kinds,
            )
        )
        self._report_rules[team] = level1reports.Rules(
            players=jnp.asarray(players, jnp.int32),
            guns=jnp.asarray(guns[players]),
            gun_classes=None if self.kits is None else jnp.asarray(self._gun_classes, jnp.int32),
            armour=jnp.asarray(armour[..., players], jnp.int32),
            kit_armour=None if self.kits is None else jnp.asarray(self._kit_armour),
        )


def env__send_kit_reports(self: Level1Env) -> None:
    """Queue the `kit` report events of this tick: each spawn, each resupply and each pickup that changed a kit.
    Only a round with a weapon cache has a resupply; elsewhere a kit changes by a spawn or a throw."""
    state = self.batch.state
    names = ("respawns", "resupplied", "explosive_count", "kit_row", "night_vision_gear")
    core = {name: as_held(state, name) for name in names if name in state}
    gun: dict[str, Any] = {}
    if self.kits is not None:
        own = self._gun_state()
        gun = {name: as_held(own, name) for name in ("gun_list_kit", "gun_kit") if name in own}
    for team, rules in self._report_rules.items():
        self.remembers = level1reports.send(
            self.remembers, team=team, rules=rules, tick=int(self.batch.tick), core=core, gun=gun
        )


def env__held_now(self: Level1Env, team: int) -> level1held.HeldRows:
    """The orders `team`'s bots hold."""
    if f"held.{team}.kind" in self.remembers:  # a level above gives them (`level2held`)
        return level2held.held_in(self.remembers, team)
    log = self._order_log.get(team)
    if log:
        return log[-1][1]
    nobody = [[None] * len(self._team_players(team))] * self.config.rounds
    return level1held.held_rows(nobody, self._cache_rows_of)


def env__told_orders(self: Level1Env, team: int) -> level1held.HeldRows | None:
    """The orders `team`'s bots hold as their teammates know them: the newest order given at least `SHARE_DELAY`
    ago; None before the first such order."""
    if f"told.{team}.kind" in self.remembers:
        return level2held.told_in(self.remembers, team)
    log = self._order_log.get(team, [])
    told = [k for k, (given, _) in enumerate(log) if given + SHARE_DELAY <= self.time + 1e-6]
    if not told:
        return None
    del log[: told[-1]]  # nobody asks for an older one again
    return log[0][1]


def env__ally_goals(self: Level1Env, team: int, players: np.ndarray[Any, Any]) -> Any:
    """R x L: the goal area of each bot's order as its teammates know it (a row of the area cache), -1 for none."""
    told = self._told_orders(team)
    if told is None:
        return np.full((self.config.rounds, len(players)), NEVER, np.int32)
    return jnp.where(told.kind != NEVER, told.area, NEVER)


def env__ally_plan_reading(
    self: Level1Env, team: int, position: np.ndarray[Any, Any], remembered: Mapping[str, Any]
) -> dict[str, Any]:
    """The ally velocity and next waypoint columns of `team`'s players (R x L x L rows). The velocity comes with
    the teammate's last known place (`mapgen.sim.level1mates`): 0 before the first, and off the tactical map, which
    shows no motion. The waypoint is the next area centre of the teammate's route ahead of its last called-out
    place, relative to the reading bot, once the order has reached the team; the goal area when the route has run
    out."""
    told = self._told_orders(team)
    if level1memory.arriving_call(int(self.batch.tick)) < 0 or told is None:
        rounds, count = position.shape[:2]
        waypoint = to_device(np.zeros((rounds, count, count, 3), np.float32))
    else:
        waypoint = level1held.ally_waypoints(self._area_tables_of_map, told, remembered["called_places"], position)
    return {"ally_velocity": remembered["ally_velocity"], "ally_next_waypoint": waypoint}


def env__ally_report_reading(self: Level1Env, team: int) -> dict[str, Any]:
    """The ally known flag and report age of `team`'s players (R x L x L rows): whether a teammate's `kit`
    report reached the team `SHARE_DELAY` after it was sent, and its age. The kit itself is not an input of
    level 1. A bot's own row stays unknown."""
    return level1reports.reading(self.remembers, team=team, tick=int(self.batch.tick))


def env__record(self: Level1Env, sees_mate: np.ndarray[Any, Any] | None = None) -> None:
    """Keep what the world looked like now, so a team channel can report it later. Old snapshots are dropped
    once no channel can ask for them. `sees_mate` (R x P x P) is the teammate sight of this tick; None (before the
    first step) sees nobody."""
    state, tick = self.batch.state, int(self.batch.tick)
    self._note_marks()
    grenade = self._hear() if self.config.live_grenades else None
    if self.config.contract:
        self._send_kit_reports()
    self._remember(tick, sees_mate, grenade)
    self._before = jnp.array(as_held(state, "respawns"))
    if self._hints:
        self._take_hints(tick)


def env__remember(self: Level1Env, tick: int, sees_mate: Any, sees_grenade: Any) -> None:
    """Put this tick into the memory of the team (`level1memory.record`)."""
    state = self.batch.state
    rounds, agents = self.death_counts.shape
    call = level1memory.arriving_call(tick)
    guns = as_held(self._gun_state(), "gun_kit") if self.config.combat else self._guns_in_hand()
    self.remembers = level1recall.record(
        self.config.team_skills,
        self.config.position_noise,
        self._record_seats,
        (self.config.armour_misread, self.config.weapon_misread),
        memory=self.remembers,
        world=level1memory.World(
            alive=as_held(state, "alive"),
            positions=as_held(state, "positions"),
            respawns=as_held(state, "respawns"),
            deaths=self.death_counts,
            sees=None,
            sees_mate=np.zeros((rounds, agents, agents), bool) if sees_mate is None else sees_mate,
            held=guns,
            sees_grenade=np.zeros((rounds, agents), bool) if sees_grenade is None else sees_grenade,
            habits=None,
        ),
        last_tick=self._last_seen(),
        draws=level1memory.host_draws(self.seed, tick, rounds, agents),
        at=(tick, call, level1memory.call_tick(call)),
    )


def env__last_seen(self: Level1Env) -> Any:
    """R x A x A: the tick at which each agent last saw each other one."""
    return as_held(self.batch.hook_state[self.batch.hooks.index(self._memory)], "last_tick")


def env__record_seats(self: Level1Env) -> tuple[Any, Any, Any]:
    team = np.asarray(self.batch.team)
    on_map = map_shows(team, self.config.team_skills)
    return jnp.asarray(team), jnp.asarray(on_map), jnp.asarray(self._habits, jnp.float32)


def env__feed_deaths(self: Level1Env, tick: int) -> Any:
    """R: the enemy deaths the kill feed shows at `tick`: those up to `kill_feed_delay` before."""
    return level1recall.fed_deaths(self.remembers, tick - FEED_TICKS, self._enemy_mask)


def env__enemy_mask(self: Level1Env) -> Any:
    return jnp.asarray(np.asarray(self.batch.team) != LEARNER_TEAM)


def env__take_hints(self: Level1Env, tick: int) -> None:
    """Keep what the plugin shows of the live values at this tick (`level1hints`)."""
    rules = self.rules
    assert rules is not None
    own = self.batch.hook_state[self.batch.hooks.index(rules)]
    core_alive = as_held(self.batch.state, "alive")
    low_line = rules._lives_limits[1]
    alive, pool, countdown, running = level1hints.lives(
        core_alive,
        rules._attacks,
        as_held(own, "pool"),
        as_held(own, "countdown"),
        low_line,
    )
    self.remembers = level1hints.take(
        self.remembers,
        tick=tick,
        receives=core_alive[:, self._player_rows],
        alive=alive,
        pool=pool,
        countdown=countdown,
        running=running,
        feed_deaths=self._feed_deaths(tick),
    )


def env__player_rows(self: Level1Env) -> Any:
    return jnp.asarray(self._players)


def env__throws_hook(self: Level1Env) -> bool:
    """Whether the stage has the explosives hook, whose sight table, smoke and flash the item sight test uses."""
    return any(isinstance(hook, JaxExplosives) for hook in self.batch.hooks)


def env__grenade_hook(self: Level1Env) -> tuple[JaxExplosives, Any]:
    for hook, own in zip(self.batch.hooks, self.batch.hook_state, strict=True):
        if isinstance(hook, JaxExplosives):
            return hook, own
    raise Level1EnvError("live grenades need a stage with explosives on")


def env__own_explosives(self: Level1Env) -> dict[str, Any]:
    """The entries of the explosives' state that the hearing reads, left on the device."""
    _, own = self._grenade_hook()
    return {k: as_held(own, k) for k in level1hearing.OWN_KEYS if k in own}


def env__core_heard(self: Level1Env) -> dict[str, Any]:
    state = self.batch.state
    return {k: as_held(state, k) for k in level1hearing.CORE_KEYS if k in state}


def env__hearing_rules(self: Level1Env) -> level1hearing.Rules:
    hook = self._grenade_hook()[0]
    launcher = hook.features.launcher

    def reach(level_db: float) -> float:
        return float(hearing_range(np.float32(level_db)))

    impact_seen: tuple[int, ...] = ()
    dud_seen: tuple[int, ...] = ()
    shots: tuple[float, ...] = ()
    ends: tuple[float, ...] = ()
    if launcher:
        assert hook.round is not None
        fired = (hook.round, *kit_rounds())
        impact_seen = tuple(round(r.impact_seen_seconds / TICK) for r in fired)
        dud_seen = tuple(round(r.dud_seen_seconds / TICK) for r in fired)
        table = load_table()
        levels = [grenades.LAUNCHER_DB[hook.launcher_entity]]
        levels += [float(table[name]["sound"]["shot_db"]["value"]) for name in KIT_LAUNCHERS]
        shots = tuple(reach(level) for level in levels)
        impacts = [float(table[name]["sound"]["impact_db"]["value"]) for name in KIT_LAUNCHERS]
        ends = tuple(reach(level) for level in (grenades.IMPACT_DB, *impacts))
    return level1hearing.Rules(
        looks=self._look_rules,
        landing=reach(grenades.LANDING_DB),
        launcher=shots if launcher else None,
        impact=reach(grenades.IMPACT_DB),
        round_ends=ends,
        dud=reach(grenades.DUD_DB),
        impact_seen=impact_seen,
        dud_seen=dud_seen,
        charges=hook.features.c4,
        voice=reach(VOICE_DB) if self.config.voice_lines else None,
        death=death_range(),
        broken=None if self.batch.breaking is None else break_range(),
        charge_slot=hook.charge_slot if hook.features.c4 else -1,
        first_round=len(thrown.thrown_names()),
    )


def env__hearing_tables(self: Level1Env) -> level1hearing.Tables:
    # The sight grid is the batch's as it stands now.
    return self._hearing_map._replace(grid=self.batch._sight_grid, boards=self.batch._breaking)


def env__hearing_map(self: Level1Env) -> level1hearing.Tables:
    hook, table = self._grenade_hook()[0], self.batch.breaking
    agents = self.death_counts.shape[1]
    flight = None
    if hook.features.launcher:
        rects, heights, _, _, grid = hook._flight
        flight = (rects, heights, grid)
    windows = None
    if table is not None:
        windows = (table.centre[0], table.window[0] & table.glass[0], table.health[0])
    names = thrown.thrown_names()
    # The values of an item do not depend on the kind asked with it (`JaxExplosives.item_values`).
    items = hook.item_values(np.zeros(len(names), np.int32), np.arange(len(names)))
    item_kinds = tuple(str(thrown.kind_of(name)) for name in names)
    stays = np.rint(RECENT_SECONDS * np.broadcast_to(self._habit("fire_memory"), (agents,)) / TICK)
    return level1hearing.Tables(
        hook._sight,
        None,
        None,
        flight,
        jnp.asarray(self._area_light),
        windows,
        jnp.asarray(np.broadcast_to(self._habit("place_error"), (agents,)), jnp.float32),
        jnp.asarray(stays, jnp.int32),
        jnp.asarray(level1known.explosive_values(hook.kinds, hook.fuse, hook.radius, hook.damage, items, item_kinds)),
    )


def env__hear(self: Level1Env) -> Any:
    """One tick of live grenades (`level1hearing.listen`): the shouts, the sounds of this tick and the remembered
    explosives. Returns which agent sees one now (R x A, on the device)."""
    self.remembers, sees = level1hearing.listen(
        self._hearing_rules,
        self._hearing_tables(),
        self.remembers,
        core=self._core_heard(),
        own=self._own_explosives(),
        who=self._onlookers(),
        deaths=self.death_counts,
        tick=int(self.batch.tick),
        items=self._world_items() if self._feeds_items else None,
    )
    return sees


def env_charges_used(self: Level1Env, team: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """R x players of `team`: whose charge is out of its kit (laid, on its way or used up), and whose went off."""
    players = self._team_players(team)
    held = np.asarray(peek(self.batch.state, "explosive_count"))[:, players, C4]
    went = np.asarray(peek(self._grenade_hook()[1], "charge_blast_tick"))[:, players] >= 0
    return (held < dict(CHARGE_KIT)["c4"]) | went, went


def env__onlookers(self: Level1Env) -> level1sight.Onlookers:
    """Every agent as it looks now, from what the states hold."""
    state, own = self.batch.state, self.batch.hook_state[0]
    return level1sight.Onlookers(
        {k: as_held(state, k) for k in level1sight.STATE_KEYS if k in state},
        self.batch.eyes_held(),
        as_held(own, "perceived.view_yaw") if "perceived.view_yaw" in own else None,
        self._miss_dark,
    )


def env__miss_dark(self: Level1Env) -> np.ndarray[Any, Any] | None:
    """A: the chance that each agent misses a thing in full darkness; None where darkness is not played."""
    dark = self.batch.low_light
    return None if dark is None else np.minimum(dark.miss_dark * self._habit("poor_light"), 1.0).astype(np.float32)


def env__look_rules(self: Level1Env) -> level1sight.Looks:
    noise, radius = self.config.position_noise, self.batch.smoke_radius
    return level1sight.Looks(
        None if radius is None else float(radius),
        int(self.batch.smoke_life_ticks),
        (noise.concealment if noise is not None else None) or DEFAULT_COVER,
        self.batch.low_light,
    )


def env__area_light(self: Level1Env) -> np.ndarray[Any, Any]:
    return np.array([a.light for a in self.batch.sim_map.areas], np.float32)


def env__grenade_reading(self: Level1Env, players: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The `Observation.grenade_*` fields of `players`: grenades in sight now, and the sounds heard."""
    return level1hearing.reading(
        self._hearing_rules,
        self._hearing_tables(),
        players,
        memory=self.remembers,
        core=self._core_heard(),
        own=self._own_explosives(),
        who=self._onlookers(),
        tick=int(self.batch.tick),
    )


def env__count_reading(self: Level1Env, team: int, alive: np.ndarray[Any, Any], fed_alive: Any) -> dict[str, Any]:
    """The alive counts of the two teams: the own team live (the scoreboard), the enemy team as the kill feed
    showed it `kill_feed_delay` ago. With the lives switch the learners' enemy reading is the plugin's hint
    instead. The plugin shows its hints only to the Security humans, so the other seat keeps the kill-feed count
    and gets the hint fields of a hint that never came (`NEVER_AGO`, 0, 0)."""
    shape = alive.shape
    own = np.broadcast_to(alive.sum(axis=-1, keepdims=True), shape)
    enemy = jnp.broadcast_to(fed_alive[:, None], shape)
    reading = {"own_alive_count": own, "enemy_alive_count": enemy}
    if self._shows_hints:
        tick = int(self.batch.tick)
        if team == LEARNER_TEAM and self._hints:
            hints = level1hints.reading(self.remembers, tick=tick, feed_deaths=self._feed_deaths(tick))
            reading = {"own_alive_count": own, **hints}
        else:
            reading.update(level1hints.silent(shape))
    return {k: jnp.asarray(v, jnp.float32) for k, v in reading.items()}


def env__fire_reading(self: Level1Env, team: int) -> dict[str, Any]:
    """The fires that the players of `team` see, are told of and hear (`level1senses.fires`), on the device."""
    rounds, count = self.config.rounds, len(self._team_players(team))
    if self._explosives is None or not self._explosives.fire_values:
        return level1senses.no_fires(rounds, count, FIRE_SLOTS)
    reading, self.remembers = level1senses.fires(
        self._sense_rules,
        team,
        self._sense_tables,
        (self._recall_seats[team].players, self._recall_seats[team].habits),
        memory=self.remembers,
        core=self._core_sensed(),
        who=self._onlookers(),
        tick=int(self.batch.tick),
    )
    return reading


def env__core_sensed(self: Level1Env) -> dict[str, Any]:
    state = self.batch.state
    return {k: as_held(state, k) for k in level1senses.CORE_KEYS if k in state}


def env__view_yaw(self: Level1Env) -> Any:
    """R x A: where each agent looks, radians; 0 where no hook keeps the views."""
    own = self.batch.hook_state[0]
    if "perceived.view_yaw" in own:
        return as_held(own, "perceived.view_yaw")
    return np.zeros(self.death_counts.shape, np.float32)


def env__sense_rules(self: Level1Env) -> level1senses.Rules:
    fires = {} if self._explosives is None else self._explosives.fire_values
    noise = self.config.health_noise
    return level1senses.Rules(
        looks=self._look_rules,
        flash=None if noise is None else float(noise.flash),
        mark_seconds=MARK_SECONDS,
        quarter=HIT_QUARTER,
        ranges=self._fire_ranges() if fires else (),
        share_ticks=SHARE_DELAY / TICK,
        slots=FIRE_SLOTS,
    )


def env__fire_ranges(self: Level1Env) -> tuple[float, ...]:
    """How far the fire of each row of the explosives' value tables is heard: as its kind, and the fire of a
    launcher round by the sound of its end."""
    hook = self._explosives
    assert hook is not None
    table, first = load_table(), len(thrown.thrown_names())
    acts = [*hook.kinds, "", *hook._item_acts]
    levels = [hook.fire_values[k].sound_db if k in FIRE_KINDS else 0.0 for k in acts]
    for n, name in enumerate(KIT_LAUNCHERS):
        if hook._item_acts[first + n] in FIRE_KINDS:
            levels[len(hook.kinds) + 1 + first + n] = float(table[name]["sound"]["impact_db"]["value"])
    return tuple(float(hearing_range(level)) if level > 0.0 else 0.0 for level in levels)


def env__sense_tables(self: Level1Env) -> level1senses.Tables:
    hook, batch = self._grenade_hook()[0], self.batch
    g = batch.geometry
    return level1senses.Tables(
        (hook._fire_ticks, hook._fire_spread, hook._fire_start_radius, hook._fire_radius),
        batch._sight_grid,
        batch._breaking,
        hook._sight,
        jax.tree.map(
            jnp.asarray, (np.asarray(g.rects, np.float32), np.asarray(g.heights, np.float32), area_grid(g.rects))
        ),
    )


def env__note_marks(self: Level1Env) -> None:
    """Fix the direction of each new hit mark (`level1senses.note_marks`)."""
    self.remembers = level1senses.note_marks(self._sense_rules, self.remembers, self._core_sensed(), self._view_yaw())


def env__body_reading(self: Level1Env, team: int) -> dict[str, Any]:
    """What each player of `team` feels: its health, the last hit and its deafness (`level1senses.body`)."""
    age = None
    if self.config.health_noise is not None:
        age = as_held(self.batch.hook_state[self.batch.hooks.index(self._engagement)], "health_age")
    felt, self.remembers = level1senses.body(
        self._sense_rules,
        self._recall_seats[team].players,
        self.remembers,
        self._core_sensed(),
        yaw=self._view_yaw(),
        hit_age=age,
        tick=int(self.batch.tick),
    )
    return felt


def env__heard_fire(self: Level1Env, team: int) -> dict[str, Any]:
    """The heard-fire slots of `team`'s players, from the buffers of the fire perception hook."""
    own = self.batch.hook_state[0]
    time = np.asarray(peek(own, f"perceived.heard_time.{team}"), np.float32)
    known = ~np.isnan(time)

    def zero(values: Any) -> Any:
        return to_device(np.where(known, values, 0.0).astype(np.float32))

    return {
        "heard_ago": zero(float(self.batch.time) - time),
        "heard_bearing": zero(peek(own, f"perceived.heard_yaw.{team}")),
        "heard_distance": zero(peek(own, f"perceived.heard_distance.{team}")),
        "heard_known": to_device(known),
    }


def env__heard_steps(self: Level1Env, team: int, players: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The heard-step rows of `team`'s players, from the buffers of the fire perception hook."""
    own = self.batch.hook_state[0]
    buffers = StepBuffers(*(peek(own, f"steps.{name}.{team}") for name in StepBuffers._fields))
    side = np.asarray(self.batch.team)
    mates = side[players][:, None] == side[None, :]
    memory = self._habit("fire_memory")[players]
    rows = stepperception.rows(buffers, now=float(self.batch.time), mates=mates, memory=memory)
    return {f"step_heard_{name}": to_device(value) for name, value in rows._asdict().items()}


def env__seen_fire(self: Level1Env, team: int, position: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The seen-impact slots of `team`'s players, from the buffers of the fire perception hook."""
    own = self.batch.hook_state[0]
    time = np.asarray(peek(own, f"perceived.seen_fire_time.{team}"), np.float32)
    kind = peek(own, f"perceived.seen_fire_kind.{team}")
    known = ~np.isnan(time)
    place = np.asarray(peek(own, f"perceived.seen_fire_position.{team}"), np.float32) - position[:, :, None, :]
    return {
        "seen_fire_ago": to_device(np.where(known, float(self.batch.time) - time, 0.0).astype(np.float32)),
        "seen_fire_position": to_device(np.where(known[..., None], place, 0.0).astype(np.float32)),
        "seen_fire_kind": to_device(kind[..., None] == np.arange(len(SEEN_KINDS))),
        "seen_fire_known": to_device(known),
    }


def env__area_rows(  # noqa: PLR0917 - mirrors Level1Env._area_rows with explicit env parameter
    self: Level1Env,
    players: np.ndarray[Any, Any],
    alive: np.ndarray[Any, Any],
    remembered: dict[str, Any],
    orders: level1held.HeldRows | None,
    ahead: Any,
) -> dict[str, Any]:
    """The area set of each of `players` (`level1areas`). Enemies count where each learner last saw them, teammates
    where it last knew them to be, its own area included. `orders` are what the bots hold (None: no contract) and
    `ahead` the waypoints of their routes;
    the throw and under-fire columns stay empty until their inputs exist."""
    rows, rounds = self.config.area_rows, self.config.rounds
    count = len(players)
    if self._areas is None or rows == 0:
        width = len(FEATURES) + (len(AREA_COLUMNS) if self.config.contract else 0)
        return {
            "area_ids": to_device(np.full((rounds, count, rows), -1, np.int32)),
            "area_features": to_device(np.zeros((rounds, count, rows, width), np.float32)),
            "area_mask": to_device(np.zeros((rounds, count, rows), np.bool_)),
        }
    standing = peek(self.batch.state, "positions")[:, players]
    inside = peek(self.batch.state, "area_index")[:, players]
    area = self._cache_row[inside]
    team = self._team_of(players)
    goal = self._cache_rows_of(peek(self.batch.hook_state[0], f"state.{team}.1"))
    if orders is None:
        ordered = jnp.full((rounds, count, WAYPOINTS + 1), NEVER, jnp.int32)
    else:
        goals = jnp.where(orders.kind != NEVER, orders.area, NEVER)
        ordered = jnp.concatenate([goals[..., None], ahead], axis=-1)
    plans = self._ally_goals(team, players) if self.config.contract else np.full((rounds, count), NEVER, np.int32)
    zone = np.zeros((rounds, len(self._areas.ids)), bool)
    if self.config.contract:
        for r, ids in enumerate(self._resupply_zones(team)):
            own = self._cache_rows_of(np.asarray(ids, np.int64))
            zone[r, own[own >= 0]] = True
    ids, features, mask = level1areas.area_views(
        self._area_tables_of_map,
        level1areas.Known(
            reads=alive & (area >= 0),
            area=area,
            goal=np.where(goal >= 0, goal, area),
            ordered=ordered,
            has_order=ordered[..., 0] >= 0,
            position=standing,
            enemy=remembered["enemy_position"],
            enemy_known=remembered["enemy_known"],
            # The areas of the places each bot knows of its living teammates (the scoreboard shows who lives).
            mate_area=jnp.asarray(self._cache_row)[self.batch.areas_under(remembered["mate_place"])],
            mate_known=remembered["ally_place_known"] & alive[:, None, :],
            mate_goal=plans,
            zone=zone,
        ),
        self._cache_number,
        self._throws_reach(),
        rows=rows,
        contract=self.config.contract,
    )
    return {"area_ids": ids, "area_features": features, "area_mask": mask}


def env__cache_rows_of(self: Level1Env, ids: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.int32]]:
    """The rows of the area cache with the area `ids`, -1 for an id that is no area of the map."""
    assert self._areas is not None
    order = np.asarray(self._areas.ids)
    at = np.minimum(np.searchsorted(order, ids), len(order) - 1)
    return np.asarray(np.where(order[at] == ids, at, NEVER), np.int32)


def env__throws_reach(self: Level1Env) -> tuple[Any, ...] | None:
    """What `level1areas.throw_reaches` reads: which areas a standing throw reaches (None without throws). A throw
    through a window that is far from its target counts once the window is gone."""
    if self._throw_tables is None:
        return None
    hook, table, pairs = self._grenade_hook()[0], self.batch._breaking, None
    if hook.window_throws is not None and table is not None:
        here, there, panes = hook.window_throws
        gone = peek(self.batch.state, "breaking_taken") >= np.asarray(table.health[0])
        clear = (gone[:, None, : panes.shape[1]] | ~panes[None]).all(axis=-1)
        pairs = (here, there, clear)
    return hook._throw[0], hook._throw_target, pairs


def env__resupply_zones(self: Level1Env, team: int) -> list[tuple[int, ...]]:
    """The areas where a bot of `team` gets a new kit in each round; none in a round without a resupply."""
    rounds = self.config.rounds
    if self._resupply is None:
        return [()] * rounds
    zones = [
        next((z.nav_areas for z in (s.attacker_spawn, s.defender_spawn) if z and z.team == team), ())
        for s in self.sim_map.stages
    ]
    if self._outer is None:
        return [zones[0]] * rounds
    # Each stage of a level above has spawn zones of its own.
    return [zones[min(int(stage), len(zones) - 1)] for stage in peek(self.batch.state, "stage")]


def env__resupply_reading(self: Level1Env, players: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The seconds until each of `players` can get a new kit again; nothing in a round without a resupply."""
    if self._resupply is None or not self.config.contract:
        return {}
    due = np.asarray(self.batch.hook_state[self.batch.hooks.index(self._resupply)]["next_tick"])[:, players]
    return {"resupply_in": to_device((np.maximum(due - self.batch.tick, 0) * TICK).astype(np.float32))}


def env__team_of(self: Level1Env, players: np.ndarray[Any, Any]) -> int:
    return int(self.batch.team[players[0]])


def env__recall_rules(self: Level1Env) -> level1recall.Rules:
    return level1recall.Rules(
        noise=self.config.position_noise,
        dark=self.batch.low_light,
        smoke_radius=None if self.batch.smoke_radius is None else float(self.batch.smoke_radius),
        smoke_life=int(self.batch.smoke_life_ticks),
        mark_noise=self.config.team_skills.mark_noise,
        grenades=self.config.live_grenades,
    )


def env__recall_tables(self: Level1Env) -> level1recall.Tables:
    batch, reads = self.batch, self._gun_stats is not None and self.config.kit_stats
    lit = level1recall.lit_agents(self.config.position_noise, len(batch.team))
    guns = jnp.asarray(self._gun_stats, jnp.float32) if reads else None
    wrong = jax.tree.map(jnp.asarray, wrong_guns(self._gun_weapons)) if reads else None
    return level1recall.Tables(batch.area_tables(), jnp.asarray(self._area_light), jnp.asarray(lit), guns, wrong)


def env__recall_seats(self: Level1Env) -> dict[int, level1recall.Seats]:
    """Who recalls in each team, on the device."""
    team = np.asarray(self.batch.team)
    return {
        t: jax.tree.map(
            jnp.asarray,
            level1recall.Seats(np.flatnonzero(team == t), np.flatnonzero(team == o), team == o, self._habits),
        )
        for t, o in ((LEARNER_TEAM, OPPONENT_TEAM), (OPPONENT_TEAM, LEARNER_TEAM))
    }


def env__core_held(self: Level1Env) -> dict[str, Any]:
    state = self.batch.state
    return {k: as_held(state, k) for k in level1recall.CORE_KEYS if k in state}


def env__remembered(self: Level1Env, team: int) -> dict[str, Any]:
    """What the players of `team` recall of the enemies and of each other (`level1recall.recall`), on the
    device."""
    sight = self.batch.hook_state[self.batch.hooks.index(self._memory)]
    seats, now = self._recall_seats[team], int(self.batch.tick)
    shape = (self.config.rounds, len(seats.players), len(seats.enemies), 3)
    return level1recall.recall(
        self._recall_rules,
        team,
        self._recall_tables,
        seats,
        level1recall.Moment(now, level1memory.call_tick(level1memory.arriving_call(now)), now - FEED_TICKS),
        memory=self.remembers,
        core=self._core_held(),
        sight={k: as_held(sight, k) for k in ("last_tick", "last_position")},
        errors=_slow_errors(self.seed, now, team, shape),
        worn=self.worn_armour() if self.config.armour_classes else None,
    )


def env__habit(self: Level1Env, name: str) -> np.ndarray[Any, Any]:
    """A: the habit `name` (`mapgen.sim.habits`) of each agent, the same in every round."""
    return np.asarray(self._habits[:, habits.HABITS.index(name)])


def env__gun_state(self: Level1Env) -> Mapping[str, Any]:
    """The guns of every agent in the engagement's state."""
    state: Mapping[str, Any] = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
    return state


def env__guns_in_hand(self: Level1Env) -> np.ndarray[Any, Any]:
    """R x A: the row of the gun catalogue that each agent holds, from its kit, a switch or a pickup."""
    if self.config.combat:
        return peek(self._gun_state(), "gun_kit")
    shape = peek(self.batch.state, "alive").shape
    return np.broadcast_to(np.arange(shape[1]), shape)


def env_worn_armour(self: Level1Env) -> np.ndarray[Any, Any] | None:
    """R x A: the armour class each agent wears in its life now; None when no armour is played."""
    if self.kits is None:
        return self.armour_class
    return np.asarray(self._kit_armour[peek(self.batch.state, "kit_row")])


def env__own_guns(self: Level1Env, players: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The gun rows of each of `players` (`mapgen.sim.level1guns`); nothing without `Level1Config.sees_guns`."""
    if self._gun_stats is None:
        return {}
    place = level1guns.places(self._gun_order, peek(self.batch.state, "respawns"))
    rows, mask = level1guns.gun_rows(self._gun_state(), self._engagement._guns, self._gun_stats, place)
    return {
        "gun_rows": to_device(rows[:, players]),
        "gun_mask": to_device(mask[:, players]),
        "gun_place": to_device(place[:, players]),
    }


def env__own_armour(self: Level1Env, players: np.ndarray[Any, Any]) -> dict[str, Any]:
    """R x L x `ARMOUR_CLASSES`: the one-hot class each of `players` wears; nothing without `armour_classes`."""
    worn = self.worn_armour()
    if worn is None or not self.config.armour_classes:
        return {}
    return {"own_armour": to_device(np.eye(len(ARMOUR_CLASSES), dtype=np.float32)[worn[:, players]])}
