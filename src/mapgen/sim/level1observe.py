"""The observation of one team as one compiled function of state, tables and draws (`assemble`).

`read` collects what it takes: `Fixed` (what is compiled in), `Maps` (tables that stand for a play) and `Live` (what
changes from tick to tick). `Level1Env.knowledge` assembles the same from the host and is the reference of
`tests/sim/test_level1observe.py`.

`Live.given` holds the readings whose rules are not compiled yet, under the names of the `Observation` fields: the own
level-0 state, the teammates' kit reports and the announced counts. They are read on the host."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    level1areas,
    level1guns,
    level1hearing,
    level1held,
    level1hints,
    level1items,
    level1memory,
    level1recall,
    level1senses,
    level1sight,
    stepperception,
    weaponlights,
)
from mapgen.sim import (
    level1env as env_,
)
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import _EYE_KEYS, _areas_under, _every_eye, as_held
from mapgen.sim.jaxguns import capacity
from mapgen.sim.level1contract import FIELDS as CONTRACT_FIELDS
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Knowledge, Level1Env, Observation

# What the observation reads of the core state beside the keys of the compiled readings.
CORE_KEYS = (
    *("alive", "positions", "area_index", "health", "respawns", "protected", "suppression", "under_water"),
    "restricted",
    *("explosive_count", "can_plant", "plant_point", "prone", "round_over", "mode_seen", "sights", "kit_row"),
    *("night_vision_gear", "night_vision_order", "siderail_kind", "siderail_on", "breaking_taken", "stage"),
    *("smoke_center", "smoke_until"),
)
_GUN_KEYS = ("gun_kit", "gun_estimate", "gun_mags", "gun_list_kit", "gun_list_estimate", "gun_list_mags", "gun_hand")


class Fixed(NamedTuple):
    """Python values that shape the program."""

    team: int
    rounds: int
    players: tuple[int, ...]
    opponents: tuple[int, ...]
    player_slots: int
    area_rows: int
    has_areas: bool
    contract: bool
    heads: bool
    combat: bool
    level0_state: bool
    fire_rows: bool
    footsteps: bool
    armour_classes: bool
    team_counts: bool
    team_critic: bool
    episode_seconds: float
    recall: level1recall.Rules
    hearing: level1hearing.Rules | None  # None: no live grenades
    fires: level1senses.Rules | None  # None: a stage without fire
    body: level1senses.Rules
    skill_tree: Any  # the tree of the skills' state in hook 0
    stance: bool  # a level 0 is plugged in that has a bipod stance
    hook0: bool  # a level 0 is plugged in that plays this team
    recoil: bool
    sights: bool
    reach_kinds: tuple[tuple[str, int], ...]  # (field, explosive kind) of each `*_reach` but the charge's
    charges: bool


class Maps(NamedTuple):
    """Tables that stand for a play: arrays, or None where the stage has none."""

    recall: Any
    seats: Any
    hearing: Any
    senses: Any
    miss_dark: Any
    habits: Any  # A x habits
    areas: Any  # `AreaTables`
    area_order: Any  # the ids of the area cache, sorted
    cache_row: Any
    cache_number: Any
    centers: Any
    ids_of_index: Any
    light: Any
    full_light: Any
    knobs: Any
    settings: Any
    zones: Any  # stages x areas: the resupply zone of the team
    cache_middle: Any  # stages x 3
    cache_area: Any  # stages
    cache_row_target: Any  # stages: the row of the area cache of each stage's weapon cache
    throws: Any  # (throw table, throw targets, (here, there, panes, window health) or None)
    reach: Any  # by explosive kind
    land_target: Any
    area_index: Any  # by nav area id
    guns: Any
    gun_stats: Any
    gun_order: Any
    class_rows: Any
    sights_seconds: Any
    has_bipod: Any
    kit_armour: Any
    armour: Any


class Live(NamedTuple):
    """What a tick changes."""

    core: Mapping[str, Any]
    bots: Mapping[str, Any]  # hook 0
    gun: Mapping[str, Any]
    boom: Mapping[str, Any]  # the explosives
    sight: Mapping[str, Any]  # the sight memory
    resupply_next: Any
    cache_left: Any
    memory: Mapping[str, Any]
    held: level1held.HeldRows | None
    told: level1held.HeldRows | None
    waypoints: Any  # a round of callouts has arrived
    errors: Any
    tick: Any
    call_tick: Any
    time: Any
    time_left: Any
    round_left: Any
    given: Mapping[str, Any]


@functools.partial(jax.jit, static_argnames=("fixed",))
def assemble(fixed: Fixed, maps: Maps, live: Live) -> tuple[Observation, dict[str, Any]]:
    """The observation of `fixed.team` at `live.tick`, and the memory after it (hit marks and fires seen)."""
    return assembled(fixed, maps, live)[:2]


def assembled(fixed: Fixed, maps: Maps, live: Live) -> tuple[Observation, dict[str, Any], Any]:  # noqa: PLR0912, PLR0915
    """`assemble`, and R x L x E: which of the opponents (an index into `fixed.opponents`) is in each enemy slot."""
    team, rounds = fixed.team, fixed.rounds
    players = np.asarray(fixed.players)
    count = len(players)
    core, bots, given = live.core, live.bots, live.given
    alive = core["alive"][:, players]
    position = core["positions"][:, players]
    inside = core["area_index"][:, players]
    in_play = ~core["round_over"][:, None] & jnp.ones(alive.shape, bool)
    everyone = (rounds, count, count)
    ally = jnp.broadcast_to(~jnp.eye(count, dtype=bool), everyone)
    memory = dict(live.memory)
    worn = None
    if maps.kit_armour is not None:
        worn = maps.kit_armour[core["kit_row"]]
    elif maps.armour is not None:
        worn = maps.armour
    remembered = level1recall.recall(
        fixed.recall,
        team,
        maps.recall,
        maps.seats,
        level1recall.Moment(live.tick, live.call_tick, live.tick - env_.FEED_TICKS),
        memory=memory,
        core={k: core[k] for k in level1recall.CORE_KEYS if k in core},
        sight=live.sight,
        errors=live.errors,
        worn=worn if fixed.armour_classes else None,
    )

    # -- the guns --
    ammo = magazines = capacity_ = jnp.zeros(alive.shape, jnp.float32)
    if fixed.combat:
        gun = live.gun
        ammo = gun["gun_estimate"][:, players].astype(jnp.float32)
        held = {n: gun["gun_" + n] for n in ("kit", "mags")}
        magazines = env_._round_spares(maps.guns, held)[:, players]
        capacity_ = capacity(maps.guns)[gun["gun_kit"][:, players]].astype(jnp.float32)
    own_guns = {}
    if maps.gun_stats is not None:
        place = level1guns.places(maps.gun_order, core["respawns"], jnp)
        rows_, mask_ = level1guns.gun_rows(live.gun, maps.guns, maps.gun_stats, place, jnp)
        own_guns = {"gun_rows": rows_[:, players], "gun_mask": mask_[:, players], "gun_place": place[:, players]}

    # -- orders --
    orders, ahead, ordered_rows = live.held, None, {}
    if orders is not None:
        ahead = level1held.waypoints_ahead(maps.areas, orders, position, maps.cache_row[inside])
        ordered_rows = level1held.order_rows(maps.areas, orders, position, ahead, live.tick)

    rows = _area_rows(fixed, maps, live, remembered, orders, ahead)
    area_ids = rows["area_ids"]

    heads: dict[str, Any] = {}
    if fixed.heads:
        explosives = jnp.zeros((rounds, count, len(env_.EXPLOSIVE_KINDS)), jnp.int32)
        if "explosive_count" in core:
            explosives = core["explosive_count"][:, players].astype(jnp.int32)
        missing = len(env_.EXPLOSIVE_KINDS) + len(env_.FIRE_KINDS) - explosives.shape[-1]
        if fixed.fire_rows and missing > 0:
            explosives = jnp.pad(explosives, [(0, 0), (0, 0), (0, missing)])
        offset = jnp.zeros(position.shape, jnp.float32)
        if maps.centers is not None and area_ids.shape[-1] > 0:
            offset = position - maps.centers[maps.cache_row[inside]]
            offset = jnp.where(rows["area_mask"][..., :1], offset, 0.0).astype(jnp.float32)
        heads = {"explosives_held": explosives, "magazine_capacity": capacity_, "area_offset": offset}
        if fixed.contract:
            heads.update(_gun_choices(fixed, maps, live))
        if fixed.charges:
            lies = live.boom["charge_state"][:, players] == env_.LYING
            gap = live.boom["charge_at"][:, players] - position
            plants = core["can_plant"][:, players]
            surface = core["plant_point"][:, players] - position
            heads.update(
                own_charge=lies,
                own_charge_position=jnp.where(lies[..., None], gap, 0.0).astype(jnp.float32),
                own_plant=plants,
                own_plant_position=jnp.where(plants[..., None], surface, 0.0).astype(jnp.float32),
            )
        for name, kind in fixed.reach_kinds:
            heads[name] = _reaches(fixed, maps, core, area_ids, kind)

    mapped: dict[str, Any] = {}
    if fixed.heads:
        mapped = {"round_in_play": in_play}
    if fixed.level0_state:
        heads.update({n: given[n] for n in env_.LEVEL0_OWN_FIELDS})
        mapped = {n: given[n] for n in ("round_in_play", "in_weapon_lower_zone")}

    reserved: dict[str, Any] = {}
    if fixed.contract:
        sizes = {"L": count}
        reserved = {
            name: jnp.zeros((rounds, count, *(sizes[d] if isinstance(d, str) else d for d in shape)), jnp.float32)
            for name, shape in CONTRACT_FIELDS.items()
        }
        reserved["ally_known"] = given["ally_known"]
        reserved["ally_report_age"] = given["ally_report_age"]
        waypoint = jnp.zeros((rounds, count, count, 3), jnp.float32)
        if live.told is not None:
            found = level1held.ally_waypoints(maps.areas, live.told, remembered["called_places"], position)
            waypoint = jnp.where(live.waypoints, found, waypoint)
        reserved["ally_velocity"] = remembered["ally_velocity"]
        reserved["ally_next_waypoint"] = waypoint

    # -- the body, the fires, the items: the first two write the memory --
    senses_core = {k: core[k] for k in level1senses.CORE_KEYS if k in core}
    yaw = bots.get("perceived.view_yaw")
    age = live.gun.get("health_age")
    body, memory = level1senses.body(
        fixed.body,
        maps.seats.players,
        memory,
        senses_core,
        yaw=jnp.zeros(core["alive"].shape, jnp.float32) if yaw is None else yaw,
        hit_age=age,
        tick=live.tick,
    )
    who = level1sight.Onlookers(
        {k: core[k] for k in level1sight.STATE_KEYS if k in core},
        _every_eye({k: core[k] for k in _EYE_KEYS if k in core}),
        yaw,
        maps.miss_dark,
    )
    fire: dict[str, Any] = {}
    if fixed.fire_rows:
        if fixed.fires is None:
            fire = level1senses.no_fires(rounds, count, env_.FIRE_SLOTS)
        else:
            seats = (maps.seats.players, maps.seats.habits)
            fire, memory = level1senses.fires(
                fixed.fires, team, maps.senses, seats, memory=memory, core=senses_core, who=who, tick=live.tick
            )
    items = {}
    if fixed.contract:
        items = dict(
            level1items.rows(memory, team=team, class_rows=maps.class_rows, positions=position, tick=live.tick)
        )
    item_sight = {"item_in_sight": items.pop("item_in_sight")} if items else {}
    own_flames = {"own_flames": fire.pop("own_flames")} if fire else {}
    if own_flames:
        under = core.get("under_water")
        own_flames["own_air_used"] = level1senses.air_used(under, maps.seats.players)
        share = core["restricted"] if "restricted" in core else jnp.zeros_like(jnp.asarray(under))
        own_flames["own_restricted"] = share[:, maps.seats.players]

    grenades = {}
    if fixed.hearing is not None:
        grenades = level1hearing.reading(
            fixed.hearing,
            maps.hearing,
            players,
            memory=memory,
            core={k: core[k] for k in level1hearing.CORE_KEYS if k in core},
            own={k: live.boom[k] for k in level1hearing.OWN_KEYS if k in live.boom},
            who=who,
            tick=live.tick,
        )

    stage = jnp.zeros(rounds, jnp.int32)
    if "stage" in core:
        stage = jnp.clip(core["stage"], 0, maps.cache_area.shape[0] - 1)
    cache_area = maps.cache_area[stage]
    stands = cache_area >= 0
    if live.cache_left is not None:
        stands = stands & (live.cache_left > 0.0)

    counts: dict[str, Any] = {}
    if fixed.team_counts:
        own_count = jnp.broadcast_to(alive.sum(axis=-1, keepdims=True), alive.shape)
        enemy_count = jnp.broadcast_to(remembered["fed_alive"][:, None], alive.shape)
        counts = {"own_alive_count": own_count, "enemy_alive_count": enemy_count}
        counts.update({n: given[n] for n in level1hints.silent((1,)) if n in given})
        counts.update({n: given[n] for n in ("enemy_alive_count",) if n in given})
        counts = {k: jnp.asarray(v, jnp.float32) for k, v in counts.items()}

    cache: dict[str, Any] = {}
    if fixed.heads:
        has = cache_area[:, None] >= 0
        reaches = jnp.zeros(inside.shape, bool)
        if maps.throws is not None:
            target = maps.cache_row_target[stage][:, None, None]
            found = level1areas.throw_reaches(_throws(maps, core), inside[..., None], target)
            reaches = has & found[..., 0]
        gap = maps.cache_middle[stage][:, None] - position
        cache = {
            "cache_position": jnp.where(has[..., None], gap, 0.0).astype(jnp.float32),
            "cache_area": cache_area.astype(jnp.int32),
            "cache_reach": reaches,
        }

    truth = None
    if fixed.team_critic:
        order = np.concatenate([players, np.asarray(fixed.opponents)])
        living = core["alive"][:, order]
        health = jnp.where(living, jnp.clip(core["health"][:, order], 0.0, 100.0), 0.0)
        truth = env_.TeamTruth(living, health.astype(jnp.float32), core["positions"][:, order].astype(jnp.float32))

    resupply = {}
    if live.resupply_next is not None:
        due = live.resupply_next[:, players]
        resupply = {"resupply_in": (jnp.maximum(due - live.tick, 0) * TICK).astype(jnp.float32)}

    protected = core["protected"][:, players] if "protected" in core else jnp.zeros_like(alive)
    know = Knowledge(
        own=env_.OwnState(
            alive=alive,
            area=maps.ids_of_index[inside].astype(jnp.int32),
            position=position,
            goal_kind=bots[f"state.{team}.0"],
            goal_area=bots[f"state.{team}.1"],
            ammo=ammo,
            magazines=magazines,
            knobs=maps.knobs,
            health=body["health"],
            health_age=body["health_age"],
            **heads,
            **own_guns,
            **(
                {"own_armour": jnp.eye(len(env_.ARMOUR_CLASSES), dtype=jnp.float32)[worn[:, players]]}
                if worn is not None and fixed.armour_classes
                else {}
            ),
            own_protected=protected,
            own_suppression=core["suppression"][:, players] if "suppression" in core else None,
            **own_flames,
            **({"own_deaf": body["own_deaf"]} if fixed.hearing is not None else {}),
            **{n: reserved[n] for n in env_.OWN_RESERVED if n in reserved} | resupply,
            **ordered_rows,
        ),
        perception=env_.Perception(
            enemy_in_sight=remembered["enemy_in_sight"],
            ally_in_sight=remembered["ally_in_sight"],
            **_heard_fire(fixed, live),
            **_seen_fire(fixed, live, position),
            hit_direction=body["hit_direction"],
            hit_ago=body["hit_ago"],
            **grenades,
            **(_heard_steps(fixed, maps, live) if fixed.footsteps else {}),
            **fire,
            **item_sight,
        ),
        memory=env_.Memory(
            enemy_position=remembered["enemy_position"],
            enemy_seen_ago=remembered["enemy_seen_ago"],
            enemy_known=remembered["enemy_known"],
            enemy_uncertainty=remembered.get("enemy_uncertainty"),
            area_features=rows["area_features"],
            **{n: remembered[n] for n in env_.EVENT_FIELDS},
            enemy_gun=remembered.get("enemy_gun"),
            enemy_armour=remembered.get("enemy_armour"),
            **items,
        ),
        team=env_.TeamChannels(
            objective_status=jnp.zeros(rounds, jnp.int32),
            capture_progress=jnp.zeros(rounds, jnp.float32),
            ally_alive=jnp.broadcast_to(alive[:, None, :], everyone) & ally,
            **{n: remembered[n] for n in env_.TEAMMATE_FIELDS},
            **counts,
            **({"ally_saw_grenade": remembered["ally_saw_grenade"]} if fixed.hearing is not None else {}),
            **{n: reserved[n] for n in env_.TEAM_RESERVED if n in reserved},
            **({"cache_stands": stands} if fixed.heads else {}),
        ),
        map=env_.MapKnowledge(
            time=jnp.full(rounds, live.time, jnp.float32),
            time_left=live.time_left,
            settings=maps.settings,
            ally_mask=ally,
            area_mask=rows["area_mask"],
            **mapped,
            **cache,
        ),
        area_ids=area_ids,
        team_truth=truth,
        round_left=live.round_left,
        **(_skill_reading(fixed, live, remembered["order"]) if fixed.heads else {}),
    )
    seen = env_.observe(know)
    if fixed.player_slots:
        seen = seen._replace(player_slots=jnp.zeros((*seen.alive.shape, fixed.player_slots), jnp.bool_))
    return seen, memory, remembered["order"]


def _cache_rows(maps: Maps, ids: Any) -> Any:
    """`Level1Env._cache_rows_of`."""
    order = maps.area_order
    at = jnp.minimum(jnp.searchsorted(order, ids), order.shape[0] - 1)
    return jnp.where(order[at] == ids, at, env_.NEVER).astype(jnp.int32)


def _throws(maps: Maps, core: Mapping[str, Any]) -> Any:
    """`Level1Env._throws_reach`."""
    table, target, windows = maps.throws
    pairs = None
    if windows is not None:
        here, there, panes, health = windows
        gone = core["breaking_taken"] >= health
        clear = (gone[:, None, : panes.shape[1]] | ~panes[None]).all(axis=-1)
        pairs = (here, there, clear)
    return table, target, pairs


def _area_rows(  # noqa: PLR0917
    fixed: Fixed, maps: Maps, live: Live, remembered: Mapping[str, Any], orders: Any, ahead: Any
) -> dict[str, Any]:
    """`Level1Env._area_rows`."""
    players = np.asarray(fixed.players)
    count, rounds, core = len(players), fixed.rounds, live.core
    if not fixed.has_areas or fixed.area_rows == 0:
        width = len(env_.FEATURES) + (len(env_.AREA_COLUMNS) if fixed.contract else 0)
        return {
            "area_ids": jnp.full((rounds, count, fixed.area_rows), -1, jnp.int32),
            "area_features": jnp.zeros((rounds, count, fixed.area_rows, width), jnp.float32),
            "area_mask": jnp.zeros((rounds, count, fixed.area_rows), jnp.bool_),
        }
    alive = core["alive"][:, players]
    area = maps.cache_row[core["area_index"][:, players]]
    goal = _cache_rows(maps, live.bots[f"state.{fixed.team}.1"])
    if orders is None:
        ordered = jnp.full((rounds, count, env_.WAYPOINTS + 1), env_.NEVER, jnp.int32)
    else:
        goals = jnp.where(orders.kind != env_.NEVER, orders.area, env_.NEVER)
        ordered = jnp.concatenate([goals[..., None], ahead], axis=-1)
    plans = jnp.full((rounds, count), env_.NEVER, jnp.int32)
    if live.told is not None:
        plans = jnp.where(live.told.kind != env_.NEVER, live.told.area, env_.NEVER)
    zone = jnp.zeros((rounds, maps.area_order.shape[0]), bool)
    if maps.zones is not None:
        stage = core["stage"] if "stage" in core else jnp.zeros(rounds, jnp.int32)
        zone = maps.zones[jnp.minimum(stage, maps.zones.shape[0] - 1)]
    under = maps.cache_row[_areas_under(*maps.recall.lookup, remembered["mate_place"])]
    ids, features, mask = level1areas.area_views(
        maps.areas,
        level1areas.Known(
            reads=alive & (area >= 0),
            area=area,
            goal=jnp.where(goal >= 0, goal, area),
            ordered=ordered,
            has_order=ordered[..., 0] >= 0,
            position=core["positions"][:, players],
            enemy=remembered["enemy_position"],
            enemy_known=remembered["enemy_known"],
            mate_area=under,
            mate_known=remembered["ally_place_known"] & alive[:, None, :],
            mate_goal=plans,
            zone=zone,
        ),
        maps.cache_number,
        None if maps.throws is None else _throws(maps, core),
        rows=fixed.area_rows,
        contract=fixed.contract,
    )
    return {"area_ids": ids, "area_features": features, "area_mask": mask}


def _gun_choices(fixed: Fixed, maps: Maps, live: Live) -> dict[str, Any]:
    """`Level1Env.gun_choices`."""
    players = np.asarray(fixed.players)
    core = live.core
    shape = (fixed.rounds, len(players))
    held = down = aims = jnp.zeros(shape, bool)
    up = jnp.zeros(shape, jnp.float32)
    seen = jnp.zeros((*shape, env_.MODE_FEATURES), jnp.float32)
    semi = burst = jnp.zeros(shape, bool)
    if fixed.hook0:
        tables = maps.guns
        kit = live.gun["gun_kit"][:, players]
        start = tables.start_mode
        semi = (tables.has_semi & (start != env_.SEMI))[kit]
        burst = ((tables.burst_rounds > 0) & (start != env_.BURST))[kit]
        seen = core["mode_seen"][:, players]
        if fixed.stance and fixed.recoil:
            held = maps.has_bipod[kit]
            down = live.given["bipod_stance"] >= 0
        if fixed.sights:
            aims = maps.sights_seconds[kit, 0] > 0.0
            up = core["sights"][:, players]
    lights = weaponlights.own_fields(core, maps.light, maps.full_light, jnp)
    return {
        "gun_modes": jnp.stack([jnp.ones(shape, bool), semi, burst], axis=-1),
        "has_bipod": held,
        "own_bipod_down": down,
        "has_sights": aims,
        "own_sights": up,
        "own_fire_mode": seen,
        "own_lights": lights[:, players],
        "can_prone": jnp.full(shape, fixed.hook0),
    }


def _reaches(fixed: Fixed, maps: Maps, core: Mapping[str, Any], area_ids: Any, kind: int) -> Any:
    """`Level1Env._reaches` over `JaxExplosives.reaches`."""
    players = np.asarray(fixed.players)
    stage = jnp.zeros(fixed.rounds, jnp.int32)
    if "stage" in core:
        stage = jnp.clip(core["stage"], 0, maps.cache_area.shape[0] - 1)
    cache = jnp.broadcast_to(maps.cache_area[stage][:, None, None], (*area_ids.shape[:2], 1))
    area_ids = jnp.concatenate([area_ids, cache.astype(area_ids.dtype)], axis=-1)
    size = maps.area_index.shape[0]
    targets = maps.area_index[jnp.clip(area_ids, 0, size - 1)]
    known = (area_ids >= 0) & (area_ids < size) & (targets >= 0)
    here = core["area_index"][:, players]
    lying = core["prone"][:, players].astype(jnp.int32) if "prone" in core else jnp.zeros_like(here)
    reach = maps.reach[kind]
    column = maps.land_target[targets]
    found = reach[
        lying[..., None],
        jnp.minimum(here[..., None], reach.shape[1] - 1),
        jnp.minimum(column, reach.shape[2] - 1),
    ]
    return found & known


def _heard_fire(fixed: Fixed, live: Live) -> dict[str, Any]:
    """`Level1Env._heard_fire`."""
    time = live.bots[f"perceived.heard_time.{fixed.team}"].astype(jnp.float32)
    known = ~jnp.isnan(time)

    def zero(values: Any) -> Any:
        return jnp.where(known, values, 0.0).astype(jnp.float32)

    return {
        "heard_ago": zero(live.time - time),
        "heard_bearing": zero(live.bots[f"perceived.heard_yaw.{fixed.team}"]),
        "heard_distance": zero(live.bots[f"perceived.heard_distance.{fixed.team}"]),
        "heard_known": known,
    }


def _heard_steps(fixed: Fixed, maps: Maps, live: Live) -> dict[str, Any]:
    """`Level1Env._heard_steps`."""
    players = np.asarray(fixed.players)
    buffers = stepperception.StepBuffers(
        *(live.bots[f"steps.{name}.{fixed.team}"] for name in stepperception.StepBuffers._fields)
    )
    mine = np.ones(live.core["alive"].shape[1], bool)
    mine[np.asarray(fixed.opponents, np.int64)] = False
    mates = np.broadcast_to(mine, (len(players), mine.shape[0]))
    memory = maps.habits[players, env_.habits.HABITS.index("fire_memory")]
    rows = stepperception.rows(buffers, now=live.time, mates=mates, memory=memory, xp=jnp)
    return {f"step_heard_{name}": value for name, value in rows._asdict().items()}


def _seen_fire(fixed: Fixed, live: Live, position: Any) -> dict[str, Any]:
    """`Level1Env._seen_fire`."""
    team, bots = fixed.team, live.bots
    time = bots[f"perceived.seen_fire_time.{team}"].astype(jnp.float32)
    kind = bots[f"perceived.seen_fire_kind.{team}"]
    known = ~jnp.isnan(time)
    place = bots[f"perceived.seen_fire_position.{team}"].astype(jnp.float32) - position[:, :, None, :]
    return {
        "seen_fire_ago": jnp.where(known, live.time - time, 0.0).astype(jnp.float32),
        "seen_fire_position": jnp.where(known[..., None], place, 0.0).astype(jnp.float32),
        "seen_fire_kind": kind[..., None] == jnp.arange(len(env_.SEEN_KINDS)),
        "seen_fire_known": known,
    }


def _skill_reading(fixed: Fixed, live: Live, order: Any) -> dict[str, Any]:
    """`Level1Env._skill_reading`."""
    team, tree = fixed.team, fixed.skill_tree
    state = jax.tree_util.tree_unflatten(tree, [live.bots[f"state.{team}.{k}"] for k in range(tree.num_leaves)])
    last = state.skills.last._replace(move_next=None)
    agents = jnp.asarray(np.asarray(fixed.opponents))[order]  # R x L x E
    hit = agents == last.aim_at[..., None]
    slot = jnp.where(hit.any(axis=-1) & (last.aim_at >= 0), hit.argmax(axis=-1), -1).astype(jnp.int32)
    return {"skill_intent": last, "skill_aim_slot": slot}


def fixed_of(env: Level1Env, team: int) -> Fixed:
    """What `assemble` compiles in for `team`."""
    config, batch = env.config, env.batch
    hook: Any = env._level0_hook
    hook0 = hook is not None and team in hook.team_rows and config.combat
    stance = hook0 and hook.learners_held(batch.hook_state[0], team)[0]["motor"].bipod_stance is not None
    reach = []
    if config.heads and env.explosives.fire:
        reach += [("molotov_reach", env_.FIRE), ("incendiary_reach", env_.INCENDIARY)]
    if config.heads and env.explosives.frag:
        reach.append(("bundle_reach", env_.BUNDLE))
    charges = bool(config.heads and env.explosives.c4)
    if charges:
        reach.append(("charge_reach", env_.C4))
    opponents = batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
    burns = env._explosives is not None and env._explosives.fire_values
    return Fixed(
        team=team,
        rounds=config.rounds,
        players=tuple(int(p) for p in env._team_players(team)),
        opponents=tuple(int(p) for p in np.flatnonzero(opponents)),
        player_slots=config.player_slots,
        area_rows=config.area_rows,
        has_areas=env._areas is not None,
        contract=config.contract,
        heads=config.heads,
        combat=config.combat,
        level0_state=config.level0_state and team in env._tracks,
        fire_rows=config.fire_rows,
        footsteps=config.footsteps,
        armour_classes=config.armour_classes,
        team_counts=config.team_counts,
        team_critic=config.team_critic,
        episode_seconds=config.episode_seconds,
        recall=env._recall_rules,
        hearing=env._hearing_rules if config.live_grenades else None,
        fires=env._sense_rules if burns else None,
        body=env._sense_rules,
        skill_tree=env._policy_hook._tree[team],
        stance=bool(stance),
        hook0=bool(hook0),
        recoil=hook is not None and hook.recoil_tables is not None,
        sights=hook is not None and bool(hook.sights),
        reach_kinds=tuple(reach),
        charges=charges,
    )


def maps_of(env: Level1Env, fixed: Fixed) -> Maps:
    """The tables of `fixed.team`."""
    batch, config, team = env.batch, env.config, fixed.team
    hook: Any = env._grenade_hook()[0] if env._throws_hook() else None
    stages = env.sim_map.stages
    if env._outer is None:
        found = [env._cache]
    else:
        objectives = [stage.objective for stage in stages]
        found = [o if o is not None and o.kind == "cache" else None for o in objectives] + [None]
    middles = np.asarray([(0.0, 0.0, 0.0) if c is None else c.position for c in found], np.float32)
    middles[:, 2] += env_.CACHE_MIDDLE
    areas = np.asarray([-1 if c is None else c.nav_areas[0] for c in found], np.int32)
    zones = None
    if config.contract and env._resupply is not None:
        assert env._areas is not None
        spawns = [
            next((z.nav_areas for z in (s.attacker_spawn, s.defender_spawn) if z and z.team == team), ())
            for s in stages
        ]
        if env._outer is None:
            spawns = spawns[:1]
        zones = np.zeros((len(spawns), len(env._areas.ids)), bool)
        for k, ids in enumerate(spawns):
            own = env._cache_rows_of(np.asarray(ids, np.int64))
            zones[k, own[own >= 0]] = True
    throws = None
    if env._throw_tables is not None:
        table, windows = batch._breaking, None
        if hook.window_throws is not None and table is not None:
            windows = (*hook.window_throws, np.asarray(table.health[0]))
        throws = jax.tree.map(jnp.asarray, (hook._throw[0], hook._throw_target, windows))
    reach = {kind: jnp.asarray(hook._land_valid[..., hook._land_kind[kind]]) for _, kind in fixed.reach_kinds}
    guns = env._engagement._guns if config.combat else None
    plugged: Any = env._level0_hook
    worn = env.armour_class
    dark = config.low_light or env_.Darkness()
    jax_ = jnp.asarray
    has_areas = env._areas is not None
    return Maps(
        recall=env._recall_tables,
        seats=env._recall_seats[team],
        hearing=env._hearing_tables() if fixed.hearing is not None else None,
        senses=env._sense_tables if fixed.fires is not None else None,
        miss_dark=None if env._miss_dark is None else jax_(env._miss_dark),
        habits=jax_(env._habits, jnp.float32),
        areas=env._area_tables_of_map if has_areas else None,
        area_order=jax_(np.asarray(env._areas.ids), jnp.int32) if has_areas else None,
        cache_row=jax_(env._cache_row, jnp.int32) if has_areas else None,
        cache_number=env._cache_number if has_areas else None,
        centers=jax_(np.asarray(env._areas.centers, np.float32)) if has_areas else None,
        ids_of_index=jax_(batch.geometry.ids, jnp.int32),
        light=jax_(np.array([a.light for a in batch.sim_map.areas], np.float32)),
        full_light=jax_(dark.full_light, jnp.float32),
        knobs=jax_(env.episode.knob_matrix(len(batch.team))[np.asarray(fixed.players)]),
        settings=jax_(env.episode.settings_vector()),
        zones=None if zones is None else jax_(zones),
        cache_middle=jax_(middles),
        cache_area=jax_(areas),
        cache_row_target=jax_(np.asarray([env._area_row.get(int(a), 0) for a in areas], np.int32)),
        throws=throws,
        reach=reach,
        land_target=jax_(hook._land_target) if reach else None,
        area_index=jax_(hook.area_index) if reach else None,
        guns=guns,
        gun_stats=None if env._gun_stats is None else jax_(env._gun_stats),
        gun_order=None if env._gun_stats is None else jax_(env._gun_order),
        class_rows=env._item_tables[0] if config.contract else None,
        sights_seconds=jax_(env._engagement._sights_seconds) if fixed.hook0 and fixed.sights else None,
        has_bipod=jax_(plugged.recoil_tables.has_bipod) if fixed.hook0 and fixed.recoil else None,
        kit_armour=None if env.kits is None else jax_(env._kit_armour),
        armour=None if env.kits is not None or worn is None else jax_(worn),
    )


def live_of(env: Level1Env, fixed: Fixed) -> Live:
    """What the states hold at the batch's tick, left on the device, and the readings of the host."""
    batch, team, config = env.batch, fixed.team, env.config
    state, bots = batch.state, batch.hook_state[0]
    tick = int(batch.tick)
    core_keys = (
        *CORE_KEYS,
        *level1recall.CORE_KEYS,
        *level1senses.CORE_KEYS,
        *level1hearing.CORE_KEYS,
        *level1sight.STATE_KEYS,
        *_EYE_KEYS,
    )
    core = {k: as_held(state, k) for k in dict.fromkeys(core_keys) if k in state}
    names = [f"state.{team}.{k}" for k in range(fixed.skill_tree.num_leaves)]
    names += [f"perceived.{n}.{team}" for n in ("heard_time", "heard_yaw", "heard_distance")]
    names += [f"perceived.seen_fire_{n}.{team}" for n in ("time", "kind", "position")]
    names += [f"steps.{n}.{team}" for n in stepperception.StepBuffers._fields]
    names.append("perceived.view_yaw")
    own = {n: as_held(bots, n) for n in names if n in bots}

    def held_of(hook: Any, keys: Any) -> dict[str, Any]:
        entries = batch.hook_state[batch.hooks.index(hook)]
        return {k: as_held(entries, k) for k in keys if k in entries}

    seen_hit = () if config.health_noise is None else ("health_age",)
    gun = held_of(env._engagement, (*_GUN_KEYS, *seen_hit)) if config.combat else {}
    boom = {}
    if env._throws_hook():
        boom = {k: as_held(env._grenade_hook()[1], k) for k in level1hearing.OWN_KEYS if k in env._grenade_hook()[1]}
    sight = held_of(env._memory, ("last_tick", "last_position"))
    resupply = None
    if env._resupply is not None and config.contract:
        resupply = held_of(env._resupply, ("next_tick",))["next_tick"]
    left = None
    if env._cache_health is not None:
        left = held_of(env._cache_health, ("left",))["left"]
    players = env._team_players(team)
    orders = env._held_now(team) if config.contract else None
    told = env._told_orders(team) if config.contract else None
    call = level1memory.arriving_call(tick)
    shape = (config.rounds, len(players), len(fixed.opponents), 3)

    given: dict[str, Any] = {}
    alive = np.zeros((config.rounds, len(players)), bool)
    if config.contract:
        given.update(env._ally_report_reading(team))
    if config.team_counts and env._shows_hints:
        if team == LEARNER_TEAM and env._hints:
            given.update(level1hints.reading(env.remembers, tick=tick, feed_deaths=env._feed_deaths(tick)))
        else:
            given.update(level1hints.silent(alive.shape))
    if fixed.level0_state:
        level0 = env._own_level0(team)
        given.update({n: getattr(level0, n) for n in env_.LEVEL0_OWN_FIELDS})
        given.update(round_in_play=level0.round_in_play, in_weapon_lower_zone=level0.in_weapon_lower_zone)
    if fixed.hook0 and fixed.stance:
        plugged: Any = env._level0_hook
        tree, rows = plugged.learners_held(bots, team)
        given["bipod_stance"] = tree["motor"].bipod_stance[:, rows]

    return Live(
        core=core,
        bots=own,
        gun=gun,
        boom=boom,
        sight=sight,
        resupply_next=resupply,
        cache_left=left,
        memory=env.remembers,
        held=orders,
        told=told,
        waypoints=call >= 0,
        errors=env_._slow_errors(env.seed, tick, team, shape),
        tick=tick,
        call_tick=level1memory.call_tick(call),
        time=np.float32(env.time),
        time_left=np.asarray(np.maximum(env.clock - env.time, 0.0), np.float32) * np.ones(config.rounds, np.float32),
        round_left=np.full(config.rounds, max(config.episode_seconds - env.time, 0.0), np.float32),
        given=given,
    )


def observation(env: Level1Env, team: int = LEARNER_TEAM) -> Observation:
    """`Level1Env.observation` by `assemble`; the memory of `env` takes what the reading leaves in it."""
    fixed = fixed_of(env, team)
    seen, env.remembers = assemble(fixed, maps_of(env, fixed), live_of(env, fixed))
    return seen


__all__ = ["Fixed", "Live", "Maps", "assemble", "assembled", "fixed_of", "live_of", "maps_of", "observation"]
