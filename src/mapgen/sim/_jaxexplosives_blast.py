"""Blast, fire, contact, and tick helpers for `mapgen.sim.jaxexplosives`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from mapgen.sim import (
    breakage,
    deafness,
    directhit,
    sprinklers,
    supply,
    turning,
    viewpunch,
    water,
)
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    BUNDLE,
    C4,
    EYE_HEIGHT,
    FIRE,
    FLASH,
    GONE_OFF,
    INCENDIARY,
    LAUNCHER,
    NOTHING,
    PENDING,
    SMOKE,
    VIEW_MEMORY,
    WAITING,
    defer_launches,
    driven_yaw,
    flash_blinds,
    flash_rise,
    flash_stop_end,
    remembered_view_point,
    stand_in_yaw,
    ticks,
    turned_view,
)
from mapgen.sim.fire import (
    FIRE_RING,
    FLAME_DAMAGE,
    FLAME_SECONDS,
    FLAME_TICK_SECONDS,
    SPREAD_RADIUS,
    SPREAD_SECONDS,
)
from mapgen.sim.firesight import value_rows
from mapgen.sim.grenadeenv import (
    MAX_COOK,
)
from mapgen.sim.hullfield import STANCE_HEIGHTS
from mapgen.sim.jaxmotor import (
    aim_noise,
    allowed_throws,
    idle_intents,
)
from mapgen.sim.jaxprotection import unshielded
from mapgen.sim.jaxresupply import friendly_factor, in_own_spawn_zone
from mapgen.sim.jaxsuppression import BLAST_RISE as SUPPRESSION_RISE
from mapgen.sim.launcher_flight import (
    launcher_in_use,
)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

from mapgen.sim._jaxexplosives_tables import (
    CACHE_BLAST_DAMAGE,
    CACHE_BLAST_RADIUS,
    CACHE_FIRE_HALF_WIDTH,
    CHARGE_KEYS,
    HIT,
    HIT_FUSE_TICKS,
    LAUNCH_STREAM,
    LYING,
    NEVER_THREW,
    SET_OFF_DRAW,
    SET_OFF_SECONDS,
    SET_OFF_STREAM,
    TICK_MS,
    TOUCH_STREAM,
    _can_lay,
    _hands,
    _lay,
    blasting,
    held_items,
)


def _expl_touches(  # noqa: PLR0917
    self: Any, flies: Any, own: State, throws: tuple[Any, ...], core: State, tick: Any
) -> tuple[Any, Any, Any]:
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


def _expl_off_bodies(self: Any, batch: JaxBatch, core: State, stops: Any, flights: tuple[Any, ...], key: Any) -> Any:  # noqa: PLR0917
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


def _expl_heights(core: State) -> Any:
    """How high the hull of each player is in its stance."""
    still = jnp.zeros(core["alive"].shape, jnp.int32)
    stance = jnp.where(core["crouched"], 1, still) if "crouched" in core else still
    stance = jnp.where(core["prone"], 2, stance) if "prone" in core else stance
    return jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]


def _expl_meets(self: Any, core: State, shooter: Any, eye: Any, values: Any, flown: tuple[Any, ...]) -> tuple[Any, ...]:  # noqa: PLR0917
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


def _expl_busy(self: Any, own: State, hand: Any, burning: Any, live: Any, dead: Any, tick: Any) -> Any:  # noqa: PLR0917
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


def _expl_damage_factor(self: Any, thrower: Any, in_spawn: Any) -> Any:
    """Per agent, the factor on the damage `thrower`'s explosive does to it, as the game scales every kind of
    damage: 1 for an enemy and for the thrower itself; for a teammate the friendly factor, or the spawn-area
    factor when the teammate or the thrower is in a spawn area (`in_spawn`, per agent)."""
    return friendly_factor(self._team, in_spawn, self._friendly, thrower)


def _expl_burn(  # noqa: PLR0917
    self: Any,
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


def _expl_sprinkle(  # noqa: PLR0917 - one tick of the sprinklers
    self: Any, core: State, fire: dict[str, Any], burnt: Any, struck: Any, live: Any, tick: Any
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


def _expl_fire_due(self: Any, start: Any, kinds: Any, tick: Any) -> Any:
    """How often each fire (first tick `start`, -1 for none) hits in this tick: every `_fire_every` milliseconds of
    its life, the first time one period after the start."""
    since = tick - start
    every = self._fire_every[kinds]
    due = since * TICK_MS // every - (since - 1) * TICK_MS // every
    burning = (start >= 0) & (since > 0) & (since <= self._fire_ticks[kinds])
    return jnp.where(burning, due, 0).astype(jnp.float32)


def _expl_fire_radius_now(self: Any, kinds: Any, since: Any) -> Any:
    """The radius of fires of `kinds`, `since` ticks after they started."""
    grown = jnp.minimum(since.astype(jnp.float32) * TICK / jnp.maximum(self._fire_spread[kinds], 1e-6), 1.0)
    start = self._fire_start_radius[kinds]
    return start + (self._fire_radius[kinds] - start) * grown


def _expl_burn_players(  # noqa: PLR0917
    self: Any,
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


def _expl_may_attack(core: State) -> Any:
    """Who can begin an attack: a throw, a plant or a launcher shot. Nobody with the eyes under water or too long in
    the enemy's spawn area (`mapgen.sim.jaxrestricted`). The trigger of a charge that lies already works there
    (`_trigger`)."""
    return (core["under_water"] == 0.0) & ~core.get("weapon_locked", jnp.asarray(False))


def _expl_take_requests(self: Any, core: State, own: State, tick: Any) -> State:
    """Fill the agents' free slots with this tick's throw requests."""
    agents = own["count"].shape[0]
    wanted = idle_intents(agents)._replace(throw_kind=core["throw_request_kind"], throw_area=core["throw_request_area"])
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


def _expl_tick(  # noqa: PLR0912, PLR0915
    self: Any, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any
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
            **{k: jnp.where(respawned[:, None], jnp.nan, own[k]) for k in ("stood_at", "last_position") if k in own},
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
        leaves = live & (own["command_state"] == PENDING) & (own["command_kind"] != LAUNCHER) & (land_release == tick)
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
        flight = jax.lax.while_loop(lambda loop: loop[0], lambda _: (jnp.zeros((), jnp.bool_), shot()), (fires, none))[
            1
        ]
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
