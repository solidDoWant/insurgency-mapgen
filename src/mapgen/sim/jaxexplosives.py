"""Thrown grenades, launchers, blasts and smoke on the JAX core: the rules of `mapgen.sim.explosive_use`.

`JaxExplosives` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before `JaxCheckpointRules` in the hook
list, so an attacker's launcher hit on a cache counts in the same tick. With smoke on, its setup adds the clouds to the
core state (``smoke_center``, ``smoke_until``) and sets the batch's `smoke_radius`, and the batch's sight then
lets no line through a cloud. With launchers on, it publishes the area each attacker's launcher hit this tick
(``cache_hit``, -1 for none) for the checkpoint rules.

A player's throw carries the thrower's own velocity. The landing table is built for a thrower that stands still, so
at the release the hook moves the landing point by the thrower's horizontal velocity times the seconds the grenade is
in the air. The point stops at a wall, by the rule of the launcher rounds: where no nav area is, or where the area
under it does not see the area it started over.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import turning
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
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
    ExplosiveSettings,
    defer_launches,
    flash_blinds,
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
    flame_places,
)
from mapgen.sim.grenadeenv import FUSE_START, RELEASE
from mapgen.sim.jaxmotor import aim_noise, allowed_throws, idle_intents
from mapgen.sim.jaxresupply import in_own_spawn_zone, spawn_zone_table
from mapgen.sim.launcher_flight import area_grid, area_under, flight_times

# The random stream of the launcher aim and spread draws (`jax.random.fold_in` of the tick's key).
LAUNCH_STREAM = 23

# How many points of a moving thrower's shift are tested for a wall: about 16 units apart for a sprint and a long throw.
SHIFT_STEPS = 32

# `hands_free_at` of an agent that has thrown nothing in this life, in seconds: long before the round.
NEVER_THREW: Final = -1000.0

# A simulation tick in whole milliseconds.
TICK_MS = round(TICK * 1000)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State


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
        # With `record_damage`, the state also holds ``command_damage`` (commands x agents, float): the health each
        # command's blast took from each agent in the last tick. Only an exam reads it, so training leaves it off.
        if record_damage and not record_victims:
            raise ValueError("recording blast damage needs the blast victims")
        self.record_damage = record_damage
        # Whether the spawn zones of the map's stages are the game's spawn areas. Off for a training region, whose
        # stage only says where bots may appear: no agent is then in a spawn area.
        self.spawn_areas = spawn_areas
        self.policy_throws = policy_throws
        # With `view_turns`, the view the flash uses turns at the level-0 motor's standing turn limit toward the
        # nearest enemy in sight, else where an enemy was last seen or fire was heard (`VIEW_MEMORY` seconds), else
        # the move; the sight memory hook must publish the view (`JaxSightMemory(publish_view=True)`).
        self.view_turns = view_turns

    def _landing_arrays(self, batch: JaxBatch) -> None:
        """The players' throw table on the device: where a throw from an area to an area ends, whether the scripted
        thrower can make it, and the ticks from the press to the release and to the blast (the cook is the thrower's,
        so a grenade goes off as it lands)."""
        standing = self.tables.landing
        if standing is None:
            raise SimCoreError("policy throws need the tables' landing table (`explosives.build_tables`)")
        # The first axis is the thrower's stance: standing, then prone. Tables with no prone part refuse prone throws.
        prone = self.tables.landing_prone
        lying = standing._replace(valid=np.zeros_like(standing.valid)) if prone is None else prone

        def both(read: Any, dtype: Any) -> Any:
            return jnp.asarray(np.stack([batch.padded(read(t), 0, (0, 1)) for t in (standing, lying)]), dtype)

        def press(t: Any) -> Any:
            return np.maximum(RELEASE[0], t.cook)

        self._land_valid = both(lambda t: t.valid, bool)
        self._land_point = both(lambda t: t.landing, jnp.float32)
        self._land_air = both(lambda t: t.air, jnp.float32)
        self._land_release = both(lambda t: np.round(press(t) / TICK), jnp.int32)
        self._land_blast = both(lambda t: np.round((press(t) + t.flight) / TICK), jnp.int32)
        # A kind the table has no entry for (flash, fire, incendiary) is thrown as the frag is: the flight is the same.
        names = ("frag", "smoke")
        self._land_kind = jnp.asarray([names.index(k) if k in names else 0 for k in self.kinds], jnp.int32)

    def _shift(self, point: Any, area: Any, shift: Any) -> tuple[Any, Any]:
        """Where a landing `point` over `area` ends when the grenade is carried `shift` (x, y) further, and the area
        there: it stops at the last of `SHIFT_STEPS` points before a wall. It keeps its height over the floor."""
        rects, heights, grid = self._floor
        shares = jnp.linspace(0.0, 1.0, SHIFT_STEPS + 1)
        flat = point[None, :2] + shares[:, None] * shift[None]
        points = jnp.concatenate([flat, jnp.broadcast_to(point[2], (SHIFT_STEPS + 1, 1))], axis=1)
        where, covered, under = area_under(jnp, points, rects, heights, grid)
        source = jnp.where(covered[0], where[0], area)
        clear = covered & (self._sight[source][where] | (where == source))
        # The last point of the clear run from the start; a start over no area does not move.
        last = jnp.maximum(jnp.cumprod(clear.astype(jnp.int32)).sum() - 1, 0)
        moved = jnp.concatenate([flat[last], (point[2] + under[last] - under[0])[None]])
        return jnp.where(last > 0, moved, point), jnp.where(last > 0, where[last], area)

    def _carry(self, leaves: Any, points: Any, targets: Any, carried: Any) -> tuple[Any, Any]:
        """The landing points and areas of all command slots after the grenades of the slots `leaves` left the hand,
        each `carried` (x, y) by its thrower. It shifts one grenade a pass: most ticks have none, so they cost none."""

        def shift(loop: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            left, points, targets = loop
            i = jnp.argmax(left)
            point, where = self._shift(points[i], targets[i], carried[i])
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
            self.policy_throws,
            self.view_turns,
            self.record_victims,
            self.record_damage,
            self.launcher_spread,
            self.round,
        )

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0915
        rounds, agents = batch.alive.shape
        g = batch.geometry
        n = len(g.ids)
        table = self.command_table(rounds, agents, g.index)
        width = table["command_tick"].shape[1]
        if self.policy_throws:
            table = self._with_victims(self._with_policy_slots(table, agents), agents)
            ids = g.ids.astype(np.int64)
            # Padded to the batch's bucket with -1 (no area), so regions whose nav ids end elsewhere share a shape.
            lookup = np.full(batch.size(int(ids.max()) + 1), -1, dtype=np.int32)
            for area, i in g.index.items():
                lookup[area] = i
            self._area_index = jnp.asarray(lookup)
            self._static_slots = width
            self._landing_arrays(batch)
            shape = table["command_tick"].shape
            table["land_point"] = np.zeros((*shape, 3), dtype=np.float32)
            # The tick a player's grenade leaves the hand (-1: none under way) and the seconds it is then in the air.
            table["land_release"] = np.full(shape, -1, dtype=np.int32)
            table["land_air"] = np.zeros(shape, dtype=np.float32)
            # Where each living agent stood a tick ago (NaN: dead, or no tick yet), for its velocity.
            table["stood_at"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        f = jnp.float32
        self._enabled = jnp.asarray(self.features.enabled())
        self._fuse = jnp.asarray([ticks(s) for s in self.fuse], jnp.int32)
        self._damage, self._radius = jnp.asarray(self.damage, f), jnp.asarray(self.radius, f)
        self._centers = jnp.asarray(batch.padded(g.centers, 0, (0,)), f)
        self._blast = jnp.asarray(batch.padded(self.blast_matrices(n), False, (1, 2)))
        throw = np.unpackbits(self.tables.throw, axis=1, count=n).astype(bool)
        lying = np.zeros_like(throw)
        if self.tables.throw_prone is not None:
            lying = np.unpackbits(self.tables.throw_prone, axis=1, count=n).astype(bool)
        self._throw = jnp.asarray(np.stack([batch.padded(t, False, (0, 1)) for t in (throw, lying)]))
        packed = batch.sim_map.ray_visibility
        assert packed is not None
        sight = np.unpackbits(packed, axis=1, count=n).astype(bool)
        self._sight = jnp.asarray(batch.padded(sight, False, (0, 1)))
        self._smoke_ticks = jnp.asarray(ticks(self.smoke_seconds), jnp.int32)
        self._range = jnp.asarray(self.launcher_range, f)
        # Only an attacker's launcher hit counts on the cache, which belongs to the defending side.
        self._attacks = jnp.asarray(batch.team == batch.sim_map.attacking_team)
        self._team = jnp.asarray(batch.team)
        self._friendly = jnp.asarray(self.friendly_factors, f)
        zone, self._spawn_side = spawn_zone_table(batch)
        self._spawn_zone = zone & self.spawn_areas
        self._release = jnp.asarray([ticks(s) for s in RELEASE], jnp.int32)
        self._fuse_start = jnp.asarray([ticks(s) for s in FUSE_START], jnp.int32)
        self._from_pin = jnp.asarray(self.fuse_from_pin)
        self._cookable = jnp.asarray(self.cookable)
        if self.features.fuse_timing:
            table.update(self._timing_columns(table["command_tick"].shape))
        if self.features.smoke:
            batch.state["smoke_center"] = np.zeros((rounds, width, 3), dtype=np.float32)
            batch.state["smoke_until"] = np.full((rounds, width), -1, dtype=np.int32)
            batch.smoke_radius = self.smoke_radius
            batch.smoke_life_ticks = ticks(self.smoke_seconds)
        if self.features.fire:
            self._flame_places = max(flame_places(v.tick_seconds) for v in self.fire_values.values())
            # Each value as a table indexed by explosive kind; only the two fire kinds hold a fire.
            by_kind = {FIRE: self.fire_values["fire"], INCENDIARY: self.fire_values["incendiary"]}

            def column(read: Any, dtype: Any) -> Any:
                return jnp.asarray([read(by_kind[k]) if k in by_kind else 0 for k in range(len(self.kinds))], dtype)

            self._fire_ticks = column(lambda v: ticks(v.lifetime), jnp.int32)
            self._fire_spread = column(lambda v: v.spread_seconds, f)
            self._fire_start_radius = column(lambda v: v.start_radius, f)
            self._fire_radius = column(lambda v: v.radius, f)
            self._fire_damage = column(lambda v: v.damage, f)
            # The seconds between ticks in whole milliseconds, so the count of ticks in a simulation tick is exact.
            self._fire_every = column(lambda v: max(round(v.tick_seconds * 1000), 1), jnp.int32)
            self._fire_height = column(lambda v: v.height, f)
            # The batch's sight reads these: flames block a line, and a burning or backlit player is seen.
            batch.fire_sight = (self._fire_ticks, self._fire_spread, self._fire_start_radius, self._fire_radius)
            # Per command slot (the policy's slots included), a ring of `FIRE_RING` fires: where each burns, the area
            # and kind it started as and its first tick (-1: none), and which ring place the next one takes.
            slots = table["command_tick"].shape[1]
            batch.state["fire_center"] = np.zeros((rounds, slots, FIRE_RING, 3), dtype=np.float32)
            batch.state["fire_area"] = np.zeros((rounds, slots, FIRE_RING), dtype=np.int32)
            batch.state["fire_kind"] = np.full((rounds, slots, FIRE_RING), FIRE, dtype=np.int32)
            batch.state["fire_start"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
            batch.state["fire_next"] = np.zeros((rounds, slots), dtype=np.int32)
            # Per agent, the tick each of its flames goes out (the burn of `mapgen.sim.fire`); a past tick is free.
            batch.state["flame_until"] = np.full((rounds, agents, self._flame_places), -1, dtype=np.int32)
            # Which agents are prone. No simulator stance sets it yet (the gaits and the level-1 stance head have no
            # prone), so a host that models the stance writes it here; the burn reads it every tick.
            batch.state["prone"] = np.zeros((rounds, agents), dtype=bool)
        if self.features.flash:
            batch.state["view_yaw"] = np.zeros((rounds, agents), dtype=np.float32)
            # No position yet: the first tick keeps the yaw.
            batch.state["view_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
            batch.state["blind_peak"] = np.zeros((rounds, agents), dtype=np.float32)
            batch.state["blind_from"] = np.zeros((rounds, agents), dtype=np.int32)
            batch.state["blind_ticks"] = np.zeros((rounds, agents), dtype=np.int32)
        # Where the last blast that struck each agent went off, and its tick (-1 for none): the hit direction.
        batch.state["blast_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        batch.state["blast_hit_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
        # The tick of the last blast (not a burn or a bullet) that struck each agent: the engagement model's
        # suppression reads it.
        batch.state["blast_strike_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
        # When each agent's hands are free again after its last throw, in seconds: its gun is drawn from then on
        # (`mapgen.sim.jaxguns.gun_tick`).
        batch.state["hands_free_at"] = np.full((rounds, agents), NEVER_THREW, dtype=np.float32)
        if self.features.launcher or self.policy_throws:
            # Padded areas get no rectangle (NaN), so nothing is ever over one; the grid holds only real areas.
            grid = area_grid(g.rects)
            cells = batch.padded(grid[2], -1, (0, 1))
            self._floor = (
                jnp.asarray(batch.padded(g.rects, np.nan, (0,)), f),
                jnp.asarray(batch.padded(g.heights, 0, (0,)), f),
                (jnp.asarray(grid[0], f), jnp.asarray(grid[1]), jnp.asarray(cells)),
            )
        if self.features.launcher:
            batch.state["cache_hit"] = np.full(rounds, -1, dtype=np.int32)
            rects, heights, floor_grid = self._floor
            self._flight = (rects, heights, self._sight, jnp.asarray(flight_times(), f), floor_grid)
            self._aim_spread = jnp.asarray(self.aim_spread, f)
        # What each agent holds, for the observation: a resupply sets it back to the starting counts.
        self._start = jnp.asarray(table["count"][0], jnp.int32)
        batch.state["explosive_count"] = np.array(table["count"], dtype=np.int32)
        return table

    @staticmethod
    def _timing_columns(shape: tuple[int, ...]) -> State:
        """`local`: the grenade goes off at its holder (in the hand, or dropped); `release`: the tick it leaves the
        hand; `drop_tick`: the tick a holder's death dropped it (-1: never)."""
        return {
            "local": np.zeros(shape, dtype=bool),
            "release": np.full(shape, -1, dtype=np.int32),
            "drop_tick": np.full(shape, -1, dtype=np.int32),
        }

    def _with_victims(self, table: State, agents: int) -> State:
        """The command table with the blast-victim record added when `record_victims` is on."""
        if not self.record_victims:
            return table
        shape = (*table["command_tick"].shape, agents)
        extra = {"command_damage": np.zeros(shape, dtype=np.float32)} if self.record_damage else {}
        return {**table, "command_victims": np.zeros(shape, dtype=bool), **extra}

    @staticmethod
    def _with_policy_slots(table: State, agents: int) -> State:
        """The command table with one waiting slot per agent added after the scripted commands."""
        rounds = table["command_tick"].shape[0]
        extra = {
            "command_tick": np.full((rounds, agents), -1, dtype=np.int32),
            "command_agent": np.tile(np.arange(agents, dtype=np.int32), (rounds, 1)),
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
        }
        return {k: np.concatenate([table[k], extra[k]], axis=1) if k in extra else table[k] for k in table}

    def _damage_factor(self, thrower: Any, in_spawn: Any) -> Any:
        """Per agent, the factor on the damage `thrower`'s explosive does to it, as the game scales every kind of
        damage: 1 for an enemy and for the thrower itself; for a teammate the friendly factor, or the spawn-area
        factor when the teammate or the thrower is in a spawn area (`in_spawn`, per agent)."""
        mates = (self._team == self._team[thrower]) & (jnp.arange(self._team.shape[0]) != thrower)
        friendly = jnp.where(in_spawn | in_spawn[thrower], self._friendly[1], self._friendly[0])
        return jnp.where(mates, friendly, 1.0)

    def _burn(  # noqa: PLR0917
        self,
        fire: dict[str, Any],
        i: int,
        starts: Any,
        centre: Any,
        kind: Any,
        source: Any,
        live: Any,
        tick: Any,
        positions: Any,
        area: Any,
        alive: Any,
        factor: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """Start the fire of command slot `i` when `starts`, and burn the agents in the fires of that slot this
        tick (`fire` is updated in place). `factor` scales the damage per agent (`_damage_factor`); a hit that
        takes no health is no hit, so it sets nobody alight. Returns who is hurt, by how much (the fires of
        one slot add up), the centre of the nearest fire that reached each agent, and how many fires hit it."""
        place = fire["fire_next"][i] % FIRE_RING
        for name, value in (("fire_center", centre), ("fire_area", source), ("fire_kind", kind), ("fire_start", tick)):
            fire[name] = fire[name].at[i, place].set(jnp.where(starts, value, fire[name][i, place]))
        fire["fire_next"] = fire["fire_next"].at[i].add(starts.astype(jnp.int32))
        kinds = fire["fire_kind"][i]
        since = tick - fire["fire_start"][i]  # per ring place
        burning = live & (fire["fire_start"][i] >= 0) & (since < self._fire_ticks[kinds])
        grown = jnp.minimum(since.astype(jnp.float32) * TICK / jnp.maximum(self._fire_spread[kinds], 1e-6), 1.0)
        start_radius = self._fire_start_radius[kinds]
        radius = start_radius + (self._fire_radius[kinds] - start_radius) * grown
        gap = positions[:, None, :] - fire["fire_center"][i][None]  # A x ring x 3
        across = jnp.linalg.norm(gap[..., :2], axis=-1)
        near = (across < radius[None]) & (jnp.abs(gap[..., 2]) <= self._fire_height[kinds][None])
        reach = self._blast[kinds, fire["fire_area"][i]][:, area].T  # A x ring
        # A fire deals damage every `_fire_every` milliseconds: the ticks that fall in this simulation tick.
        every = self._fire_every[kinds]
        due = ((since + 1) * TICK_MS // every - since * TICK_MS // every).astype(jnp.float32)  # per ring place
        falloff = jnp.maximum(1.0 - across / jnp.maximum(radius[None], 1.0), 0.0)
        damage = jnp.where(
            burning[None] & near & reach & alive[:, None],
            self._fire_damage[kinds][None] * due[None] * falloff * factor[:, None],
            0.0,
        )
        hits = damage > 0.0
        # The nearest fire (by distance) among the ones that reached the agent gives the hit direction.
        across = jnp.where(hits, across, jnp.inf)
        return (
            hits.any(axis=-1),
            damage.sum(axis=-1),
            fire["fire_center"][i][jnp.argmin(across, axis=-1)],
            hits.sum(axis=-1),
        )

    def _burn_players(  # noqa: PLR0917
        self, until: Any, prone: Any, ignited: Any, health: Any, alive: Any, positions: Any, live: Any, tick: Any
    ) -> tuple[Any, Any, Any]:
        """One tick of the players' burn: the flames already lit deal damage, a prone or dead player's go out, a
        burning player sets the others near it alight once a second, and the fire's hits (`ignited`) add a flame.
        Returns the health, the alive flags and the flames' end ticks."""
        flames = (until > tick).sum(axis=-1)
        every = max(round(FLAME_TICK_SECONDS * 1000), 1)
        due = ((tick + 1) * TICK_MS // every - tick * TICK_MS // every).astype(jnp.float32)
        hurt = live & alive & (flames > 0)
        health = jnp.where(hurt, jnp.maximum(health - FLAME_DAMAGE * flames * due, 0.0), health)
        alive = alive & ~(hurt & (health <= 0.0))
        until = jnp.where((prone | ~alive)[:, None], -1, until)
        burning = alive & ((until > tick).sum(axis=-1) > 0)
        spread_every = round(SPREAD_SECONDS * 1000)
        spread = (tick + 1) * TICK_MS // spread_every - tick * TICK_MS // spread_every > 0
        gap = jnp.linalg.norm(positions[:, None, :] - positions[None], axis=-1)  # target x source
        near = burning[None] & (gap <= SPREAD_RADIUS) & ~jnp.eye(gap.shape[0], dtype=bool)
        lit = jnp.where(spread & live & alive & ~prone, near.sum(axis=-1), 0)
        lit = lit + jnp.where(live & alive & ~prone, ignited, 0)
        # The new flames take the places that end first (free places first).
        rank = jnp.argsort(jnp.argsort(until, axis=-1), axis=-1)
        taken = rank < jnp.minimum(lit, until.shape[-1])[:, None]
        until = jnp.where(taken, tick + ticks(FLAME_SECONDS), until)
        return health, alive, until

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
        take = known & (allowed.throw_kind >= 0) & free & ~core["round_over"]
        out = dict(own)
        out["command_tick"] = own["command_tick"].at[slot].set(jnp.where(take, tick, own["command_tick"][slot]))
        out["command_kind"] = (
            own["command_kind"].at[slot].set(jnp.where(take, allowed.throw_kind, own["command_kind"][slot]))
        )
        out["command_target"] = own["command_target"].at[slot].set(jnp.where(take, target, own["command_target"][slot]))
        out["command_state"] = own["command_state"].at[slot].set(jnp.where(take, WAITING, own["command_state"][slot]))
        return out

    def tick(  # noqa: PLR0912, PLR0915
        self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any
    ) -> tuple[State, State]:
        if self.policy_throws:
            own = self._take_requests(core, own, tick)
        count, state, blast_tick = own["count"], own["command_state"], own["blast_tick"]
        gain = core.get("grenade_gain")
        if gain is not None:
            # The grenades the engagement hook's drops gave by pickup since this hook last ran.
            count = count + gain
        resupplied = core.get("resupplied")
        if resupplied is not None:
            count = jnp.where(resupplied[:, None] & ~core["round_over"], self._start, count)
        alive, health, area, positions = core["alive"], core["health"], core["area_index"], core["positions"]
        live = ~core["round_over"]
        in_spawn = in_own_spawn_zone(self._spawn_zone, self._spawn_side, core)
        hit = core.get("cache_hit")
        if hit is not None:
            hit = jnp.full_like(hit, -1)
        smoke_center, smoke_until = core.get("smoke_center"), core.get("smoke_until")
        fire = {k: core.get(k) for k in ("fire_center", "fire_area", "fire_kind", "fire_start", "fire_next")}
        kills = own["blast_kills"]
        ignited = jnp.zeros(alive.shape, jnp.int32)
        victims = own.get("command_victims")
        damage = own.get("command_damage")
        blast_from, blast_hit_tick = core["blast_from"], core["blast_hit_tick"]
        blast_strike_tick = core["blast_strike_tick"]
        hands_free_at = jnp.where(alive, core["hands_free_at"], NEVER_THREW)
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
            blind = (core["blind_peak"], core["blind_from"], core["blind_ticks"])
        timing = self.features.fuse_timing
        local, release = own.get("local"), own.get("release")
        drop_tick = own.get("drop_tick")
        land_point = own.get("land_point")
        land_release, land_air = own.get("land_release"), own.get("land_air")
        targets = own["command_target"]
        # Who throws prone: a host that models the stance writes ``prone`` in the core state. Without it nobody does.
        lying = core["prone"].astype(jnp.int32) if "prone" in core else jnp.zeros(alive.shape, jnp.int32)
        if self.policy_throws:
            # The horizontal velocity over the last tick: a step up a stair is a snap, not a speed. An agent that was
            # dead a tick ago has none, so a respawn is not a move.
            steps = positions[:, :2] - own["stood_at"][:, :2]
            velocity = jnp.where(alive[:, None] & jnp.isfinite(steps), steps / TICK, 0.0)
            assert land_release is not None
            assert land_air is not None
            leaves = (
                live & (own["command_state"] == PENDING) & (own["command_kind"] != LAUNCHER) & (land_release == tick)
            )
            if local is not None:
                leaves = leaves & ~local
            carried = velocity[own["command_agent"]] * land_air[:, None]
            land_point, targets = self._carry(leaves, land_point, targets, carried)
        launcher = self.features.launcher
        command_tick = own["command_tick"]
        if launcher:
            launch_point, launch_armed, launch_speed = own["launch_point"], own["launch_armed"], own["launch_speed"]
            launch_origin = own["launch_origin"]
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
            flight = self.launch(
                jnp,
                positions[shooter],
                moving[shooter],
                self._centers[aim_at],
                self._aim_spread[shooter],
                draws,
                area[shooter],
                self._flight,
            )
        for i in range(state.shape[0]):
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
            used = usable & jnp.where(thrown, self._throw[lying[agent], area[agent], target], True)
            # A player's throw is level 0's: its flight, cook and fuse come from the landing table.
            players = self.policy_throws and i >= self._static_slots
            if players:
                column = self._land_kind[jnp.minimum(kind, self._land_kind.shape[0] - 1)]
                entry = (lying[agent], area[agent], target, column)
                used = used & jnp.where(thrown, self._land_valid[entry], True)
            if timing and local is not None and release is not None and drop_tick is not None:
                # The holder dies with the grenade armed in the hand: it drops and goes off on the rest of its fuse.
                # A grenade kept in the hand falls where its holder died, still on its cooked fuse.
                held = live & (state[i] == PENDING) & local[i] & thrown & ~alive[agent]
                held = held & (drop_tick[i] < 0) & (blast_tick[i] > tick)
                drop_tick = drop_tick.at[i].set(jnp.where(held, tick, drop_tick[i]))
                dropped = live & (state[i] == PENDING) & ~local[i] & thrown & ~alive[agent] & (tick < release[i])
                local = local.at[i].set(local[i] | dropped)
                drop_tick = drop_tick.at[i].set(jnp.where(dropped, tick, drop_tick[i]))
                blast_tick = blast_tick.at[i].set(jnp.where(dropped, tick + self._fuse[kind], blast_tick[i]))
            count_used = used
            # The grenade is in the hand from the press until it leaves, or until it is put away again.
            hold = self._land_release[entry] if players else self._release[0]
            if timing and local is not None and release is not None:
                under = own["command_under"][i]
                hold = jnp.maximum(self._release[under], own["command_cook"][i])
                from_pin = self._from_pin[kind]
                detonation = tick + jnp.where(from_pin, self._fuse_start[under], hold) + self._fuse[kind]
                if players:
                    hold = jnp.where(thrown, self._land_release[entry], hold)
                    detonation = jnp.where(thrown, tick + self._land_blast[entry], detonation)
                # The game refuses the switch away from a cookable grenade, so it stays in the hand and goes off.
                kept = used & thrown & (own["command_cancel"][i] != 0) & ~self._cookable[kind]
                in_hand = thrown & (
                    ((own["command_cancel"][i] != 0) & self._cookable[kind]) | (tick + hold >= detonation)
                )
                count_used = used & ~kept
            free_at = (tick + hold).astype(jnp.float32) * TICK
            hands_free_at = hands_free_at.at[agent].set(jnp.where(used & thrown, free_at, hands_free_at[agent]))
            count = count.at[agent, kind].add(-count_used.astype(jnp.int32))
            distance = jnp.linalg.norm(self._centers[target] - positions[agent])
            # A launcher fires only at a target within its range; the round then flies and stops where it hits.
            in_reach = distance <= self._range
            lands = count_used & jnp.where(thrown, True, in_reach)
            state = state.at[i].set(jnp.where(due, jnp.where(lands, PENDING, NOTHING), state[i]))
            if timing and local is not None and release is not None:
                local = local.at[i].set(jnp.where(lands, in_hand, local[i]))
                release = release.at[i].set(jnp.where(lands, tick + hold, release[i]))
                fuse_at = jnp.where(thrown, detonation, tick + self._fuse[kind])
            else:
                fuse_at = tick + self._fuse[kind]
                if players:
                    fuse_at = jnp.where(thrown, tick + self._land_blast[entry], fuse_at)
            if players:
                assert land_point is not None
                taken = lands & thrown
                assert land_release is not None
                assert land_air is not None
                land_point = land_point.at[i].set(jnp.where(taken, self._land_point[entry], land_point[i]))
                land_release = land_release.at[i].set(
                    jnp.where(taken, tick + self._land_release[entry], land_release[i])
                )
                land_air = land_air.at[i].set(jnp.where(taken, self._land_air[entry], land_air[i]))
            if launcher:
                fires = lands & ~thrown
                stop, point, where, armed, speed = flight
                fuse_at = jnp.where(fires, tick + stop, fuse_at)
                target = jnp.where(fires, where, target)
                targets = targets.at[i].set(target)
                launch_point = launch_point.at[i].set(jnp.where(fires, point, launch_point[i]))
                eye = positions[agent] + jnp.asarray([0.0, 0.0, EYE_HEIGHT], positions.dtype)
                launch_origin = launch_origin.at[i].set(jnp.where(fires, eye, launch_origin[i]))
                launch_armed = launch_armed.at[i].set(jnp.where(fires, armed, launch_armed[i]))
                launch_speed = launch_speed.at[i].set(jnp.where(fires, speed, launch_speed[i]))
            blast_tick = blast_tick.at[i].set(jnp.where(lands, fuse_at, blast_tick[i]))

            off = live & (state[i] == PENDING) & (blast_tick[i] == tick)
            state = state.at[i].set(jnp.where(off, GONE_OFF, state[i]))
            at_holder = off & local[i] if local is not None else jnp.zeros_like(off)
            aimed_at = self._centers[target]
            if players:
                assert land_point is not None
                aimed_at = jnp.where(thrown, land_point[i], aimed_at)
            centre = jnp.where(at_holder, positions[agent], aimed_at)
            blasts = off & blasting(jnp, kind, self._radius)
            if launcher:
                rocket = kind == LAUNCHER
                centre = jnp.where(rocket, launch_point[i], centre)
                dud = off & rocket & ~launch_armed[i]
                blasts = blasts & ~dud
                off = off & ~dud
                # A dud does no damage to a player it hits (measured).
                dud_killed, dud_taken = jnp.zeros_like(alive), jnp.zeros_like(health)
            else:
                dud_killed, dud_taken = jnp.zeros_like(alive), jnp.zeros_like(health)
            falloff = jnp.linalg.norm(positions - centre, axis=-1) / jnp.maximum(self._radius[kind], 1.0)
            factor = self._damage_factor(agent, in_spawn)
            strength = jnp.maximum(self._damage[kind] * (1.0 - falloff), 0.0) * factor
            reach = self._blast[kind, jnp.where(at_holder, area[agent], target)]
            struck = blasts & reach[area] & alive
            if damage is not None:
                # What the blast took: a death takes only the health the victim had left.
                damage = damage.at[i].set(jnp.where(struck, jnp.minimum(strength, health), dud_taken))
            health = jnp.where(struck, jnp.maximum(health - strength, 0.0), health)
            blast_from = jnp.where(struck[:, None], centre, blast_from)
            blast_hit_tick = jnp.where(struck, tick, blast_hit_tick)
            blast_strike_tick = jnp.where(struck, tick, blast_strike_tick)
            killed = struck & (health <= 0.0)
            kills = kills + killed.sum().astype(jnp.int32)
            if victims is not None:
                victims = victims.at[i].set(killed | dud_killed)
            alive = alive & ~killed
            if fire["fire_start"] is not None:
                assert fire["fire_center"] is not None
                starts = off & ((kind == FIRE) | (kind == INCENDIARY))
                source = jnp.where(at_holder, area[agent], target)
                hurt, damaged, nearest, hits = self._burn(
                    fire, i, starts, centre, kind, source, live, tick, positions, area, alive, factor
                )
                health = jnp.where(hurt, jnp.maximum(health - damaged, 0.0), health)
                # A burn hurts like a blast does: the hit direction points at the nearest fire that reached the victim.
                blast_from = jnp.where(hurt[:, None], nearest, blast_from)
                blast_hit_tick = jnp.where(hurt, tick, blast_hit_tick)
                ignited = ignited + hits
                burnt = hurt & (health <= 0.0)
                kills = kills + burnt.sum().astype(jnp.int32)
                if victims is not None:
                    victims = victims.at[i].set(victims[i] | burnt)
                alive = alive & ~burnt
            if hit is not None:
                hit = jnp.where(off & (kind == LAUNCHER) & self._attacks[agent], target, hit)
            if flash:
                flashes = off & (kind == FLASH)
                source = jnp.where(at_holder, area[agent], target)
                sees = (self._sight[source][area] | (area == source)) & alive
                eyes = positions + jnp.asarray([0.0, 0.0, EYE_HEIGHT], jnp.float32)
                after = flash_blinds(jnp, eyes, yaw, centre, sees, tick=tick, blind=blind)
                blind = (
                    jnp.where(flashes, after[0], blind[0]),
                    jnp.where(flashes, after[1], blind[1]),
                    jnp.where(flashes, after[2], blind[2]),
                )
            if smoke_center is not None and smoke_until is not None:
                smokes = off & (kind == SMOKE)
                smoke_center = smoke_center.at[i].set(jnp.where(smokes, centre, smoke_center[i]))
                smoke_until = smoke_until.at[i].set(jnp.where(smokes, tick + self._smoke_ticks + 1, smoke_until[i]))
        flames = core.get("flame_until")
        if flames is not None:
            health, alive, flames = self._burn_players(
                flames, core["prone"], ignited, health, alive, positions, live, tick
            )
        core = {**core, "alive": alive, "health": health, "explosive_count": count}
        if flames is not None:
            core["flame_until"] = flames
        core["blast_from"], core["blast_hit_tick"] = blast_from, blast_hit_tick
        core["blast_strike_tick"] = blast_strike_tick
        core["hands_free_at"] = hands_free_at
        if flash:
            core["view_yaw"], core["view_from"] = yaw, positions
            core["blind_peak"], core["blind_from"], core["blind_ticks"] = blind
        for name, value in fire.items():
            if value is not None:
                core[name] = value
        if hit is not None:
            core["cache_hit"] = hit
        if launcher:
            own_launch = {
                "launch_point": launch_point,
                "launch_origin": launch_origin,
                "launch_armed": launch_armed,
                "launch_speed": launch_speed,
                "last_position": positions,
                "command_tick": command_tick,
            }
        else:
            own_launch = {}
        if smoke_center is not None and smoke_until is not None:
            core["smoke_center"], core["smoke_until"] = smoke_center, smoke_until
        own = {
            **own,
            "command_target": targets,
            "count": count,
            "command_state": state,
            "blast_tick": blast_tick,
            "blast_kills": kills,
            **own_launch,
        }
        if land_point is not None:
            own["land_point"], own["land_release"], own["land_air"] = land_point, land_release, land_air
            own["stood_at"] = jnp.where(alive[:, None], positions, jnp.nan)
        if local is not None and release is not None:
            own["local"], own["release"] = local, release
            if drop_tick is not None:
                own["drop_tick"] = drop_tick
        if victims is not None:
            own["command_victims"] = victims
        if damage is not None:
            own["command_damage"] = damage
        return core, own


def blasting(xp: Any, kind: Any, radius: Any) -> Any:
    """Which grenade kinds go off as a blast: not smoke, fire or incendiary (fire burns instead), and with a radius.
    `xp` is `numpy` or `jax.numpy`; `radius` is the table of the radius of each kind (a kind past its end has the
    last one's, as a device array reads it)."""
    reach = radius[xp.minimum(kind, radius.shape[0] - 1)]
    return (kind != SMOKE) & (kind != FIRE) & (kind != INCENDIARY) & (reach > 0)


__all__ = ["JaxExplosives", "blasting"]
