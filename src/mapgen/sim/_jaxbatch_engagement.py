"""Gunfire, hit detection, aim punch, weapon switching and `JaxEngagement` for `mapgen.sim.jaxbatch`."""

from __future__ import annotations

import math
from collections.abc import (
    Hashable,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
)

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    bullet_damage,
    bullet_hits,
    habits,
    jaxsuppression,
    level0recoil,
    settings,
    speedfactors,
    supply,
    weapon_slots,
    weapon_stats,
    weaponlights,
)
from mapgen.sim._jaxbatch_runtime import (
    State,
    _catalogue_guns,
    _facade_attr,
    _flash_peak,
    _weapons_of,
    agent_squared_distances,
    shared_table,
)
from mapgen.sim.constants import (
    FULL_HEALTH,
    TICK,
)
from mapgen.sim.engagement import DEFAULT_PARAMS
from mapgen.sim.explosive_use import (
    EYE_HEIGHT,
    blind_strength,
    stand_in_yaw,
)
from mapgen.sim.guns import (
    BOT_DRAW_RATE,
    Gun,
    bot_team,
    max_range,
)
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.jaxbullets import (
    BulletHits,
    Hits,
    once,
)
from mapgen.sim.jaxdrops import (
    GUN_SLOTS,
    ITEM,
    NO_LIMIT,
    PRIMARY,
    SECONDARY,
    CarryRules,
    could_see,
    initial_items,
    play_tick,
)
from mapgen.sim.jaxguns import (
    BODY_RADIUS,
    GunTables,
    agent_tables,
    best_gun,
    cone_closeness,
    deal_guns,
    draws_line,
    gun_list,
    gun_noise,
    gun_state,
    gun_tables,
    gun_tick,
    kit_used,
    magazines_carried,
    mode_seen,
    next_gun,
    noise_state,
    put_guns,
    racking_now,
    stray_chances,
    switch_guns,
)
from mapgen.sim.jaxguns import (
    NONE as NO_RELOAD,
)
from mapgen.sim.jaxmotor import (
    is_behind,
    melee_hits,
)
from mapgen.sim.jaxprotection import unshielded
from mapgen.sim.jaxresupply import (
    friendly_factor,
    in_own_spawn_zone,
    spawn_zone_table,
)
from mapgen.sim.map import crouch_only
from mapgen.sim.policy import STANCES
from mapgen.sim.settings import (
    LEVEL0_AMMO_NOISE,
    ROUND_SERVER,
    AmmoNoise,
    EngagementParams,
    GameSettings,
    HealthNoise,
)
from mapgen.sim.sights import of as sights_of
from mapgen.sim.weapon_slots import LIST_PLACES

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch
    from mapgen.sim.kit_table import KitTable


# The prefix of the gun state's keys (`mapgen.sim.jaxguns`) in the engagement hook's state.
_GUN: Final = "gun_"


# The prefix of the clock of the handling that others hear (`mapgen.sim.jaxguns.gun_noise`).
_NOISE: Final = "noise."


# The random stream (`jax.random.fold_in` of the engagement's key) of who gets a kill that several shooters share.
CREDIT_STREAM: Final = 6


# How near a teammate comes to the line of fire of one of our bots before the bot holds its fire, in units
# (`mapgen.build.puppet_level0`: `LINE_OF_FIRE_RADIUS`, and `SHOTGUN_LINE_OF_FIRE_RADIUS` for a gun with pellets), and
# how far off its line of fire (degrees) the enemy is that such a bot aims at.
HOLD_RADIUS: Final = 32.0


HOLD_RADIUS_SHOTGUN: Final = 64.0


HOLD_CONE: Final = 10.0


# The age of a hit that never came (or a life that began since).
NO_HIT_AGO: Final = 600.0


def bodies_beside_lines(feet: Any, eyes: Any, starts: Any, ends: Any) -> Any:
    """K x S x A: the squared distance of each agent's body (its feet, its eyes or the point between, whichever is
    nearest) from K lines of each of S shooters. A line goes from `starts` (S x 3) as far as `ends` (K x S x 3, from the
    start)."""
    body = jnp.stack([feet, (feet + eyes) / 2.0, eyes])[:, None, None] - starts[:, None]  # 3 x 1 x S x A x 3
    ends = ends[None, :, :, None]
    share = jnp.sum(body * ends, axis=-1) / jnp.maximum(jnp.sum(ends**2, axis=-1), 1.0)
    return jnp.sum((body - jnp.clip(share, 0.0, 1.0)[..., None] * ends) ** 2, axis=-1).min(axis=0)


class JaxEngagement:
    """The engagement model of `mapgen.sim.engagement` as a JAX hook, with every target fully exposed.

    `reactions` (seconds) and `rate_scales` (a multiplier on the kill rate), one per agent, replace the
    shared reaction time and scale one side's aim, as the stock-defender model gives the defenders their
    own; they are loop inputs, so new values reuse the compiled loop. Create one for each batch.

    `guns`, one `mapgen.sim.guns.Gun` per agent, adds fire cycles, magazines and reloads
    (`mapgen.sim.jaxguns`): a shooter then fires only the rounds its gun lets it, and each round kills
    with `1 - exp(-rate * cycle)`, so under sustained fire the kill rate is the model's rate. A target
    beyond the gun's cutoff is not hit; a round also hits other enemies and teammates near its line of
    fire by the gun's spread, pellets and friendly-fire factor (`mapgen.sim.jaxguns.stray_chances`), and
    the core's `friendly_kills` counts the teammates it killed. Without `guns` a shooter kills at the
    model's rate with no ammunition and hits only its target. `held_weapons`, one weapon name of the theater per agent,
    then says how far its rounds reach; left out, a weapon class has no range limit.

    `kits` adds guns an agent may change to: the gun catalogue is `guns` (agent i's gun is entry i) followed
    by `kits`. Writing a catalogue index to an agent's ``gun_pending`` state holds the change until the agent
    respawns or resupplies (`mapgen.sim.jaxresupply`); the weapon class of the kill rate stays the agent's.

    An agent with more than one gun (`secondaries`, `kit_table` or `drops`) carries a list of up to
    `mapgen.sim.weapon_slots.MAX_GUNS` guns, each with its own magazines and ammunition (`mapgen.sim.jaxguns.gun_list`),
    and a knife in the last place when its drawn kit has one (`_swings`).
    `secondaries` gives each agent a `mapgen.sim.guns.Gun` or ``None`` as its second gun. The first gun of the list is
    in hand after a spawn, a respawn and a resupply, which fill every gun. A policy switches with ``switch_to`` (A, in
    the core state: the place of a gun in the list, -1 to keep) or with ``switch_weapon`` (A: yes means the next gun of
    the list). The gun in hand goes away with its rounds, a reload under way stops, and the agent fires no sooner than
    the holster time of the gun it puts away plus the draw time of the one it takes
    (`mapgen.sim.jaxguns.switch_seconds`).

    ``gun_row`` (A, in the core state) is the catalogue row of the gun in hand, whether it came from the kit, a switch
    or a pickup. Damage, penetration, pellets, recoil and the weapon input of level 0 all read it.

    The guns are level 0's (`mapgen.sim.level0guns`): each waits its rack time after a spawn, a respawn and a resupply
    before its first shot, so every gun needs a measured rack time; ``racking`` in the core state says who is waiting.
    No reload starts by itself: ``reload_request`` in the core state asks for one.

    `armour_rounds` (rounds x agents x hit groups, `mapgen.sim.armour.group_factor`) scales the kill rate of the
    shots at an agent by the armour factor of the group the shooter aims at, and each hit of a bullet model by the
    factor of the group it lands in; left out, the model ignores armour.

    `aimed_zoom`, one factor per agent (`mapgen.sim.aimed_zoom.zoom_factor`), multiplies that agent's half distance:
    the sights-up view zooms in, so a target keeps its kill rate farther away. Left out, the half distance is the
    class's.

    `optics`, one optic name per agent (``none`` for iron sights), is taken from the agents' loadouts and only
    carried here. A magnified optic reaches the result through `aimed_zoom`, which the caller fills
    (`mapgen.sim.jaxplay.prepare`). No optic narrows the field of view or changes spread or sway.

    `drops` (the curriculum's drops switch, `mapgen.sim.jaxdrops`) makes a dead agent's primary guns, each with its
    loaded rounds, and its grenades items at its death position, and lets an agent pick one up. The slot of each gun
    comes from the theater (`mapgen.sim.weapon_slots`), by the names in `bullet_weapons` and `secondary_weapons`; a gun
    with no name is a primary, and one of `secondaries` a secondary. An agent holds one gun in each slot, and with
    drawn kits what its gear lets it hold. An attacker that dies in its own spawn zone drops nothing: the game keeps a
    player's weapons there, but not those of the bot team. `spawn_drops` turns that off for a map whose zones only say
    where bots appear. It presses use with ``use_press``
    (A, in the core state, which a policy or level 0 writes), aims with ``view`` (the yaw and pitch after the turn
    limits that level 0 publishes; an agent with no view cannot use) from its eye, and an item the engine's area
    sight test hides from the eye is not found. The items are ``item_*`` in the hook state. Grenades drop only when
    the explosives hook comes before this one (its ``explosive_count``), and that hook takes the grenades dropped
    (below 0) and picked up from ``grenade_gain``. The kind of the item each agent took this tick is ``picked_kind``
    (-1 for none), which `Level0Hook` gives level 0 at the next tick. Drops need guns."""

    def __init__(
        self,
        weapons: Sequence[str],
        params: EngagementParams = DEFAULT_PARAMS,
        *,
        reactions: Sequence[float] | None = None,
        rate_scales: Sequence[float] | None = None,
        guns: Sequence[Gun] | None = None,
        held_weapons: Sequence[str] | None = None,
        kits: Sequence[Gun] = (),
        secondaries: Sequence[Gun | None] | None = None,
        ammo_noise: AmmoNoise = LEVEL0_AMMO_NOISE,
        health_noise: HealthNoise | None = None,
        optics: Sequence[str] | None = None,
        aimed_zoom: Sequence[float] | None = None,
        bullet_weapons: Sequence[str] | None = None,
        secondary_weapons: Sequence[str | None] | None = None,
        theater: str = "tug",
        suppression: bool = False,
        team_kill_credit: bool = False,
        count_rounds: bool = False,
        drops: bool = False,
        armour_rounds: np.ndarray[Any, Any] | None = None,
        aim_punch: Sequence[bool] | None = None,
        kit_table: KitTable | None = None,
        spawn_drops: bool = False,
        game_settings: GameSettings = ROUND_SERVER,
        spawn_areas: bool = True,
        waited: float = 0.0,
    ) -> None:
        known = {name for name, _ in params.base_rate}
        for weapon in weapons:
            if weapon not in known:
                raise ValueError(f"weapon class {weapon!r} is not one of {sorted(known)}")
        for name, values in (
            ("reactions", reactions),
            ("rate_scales", rate_scales),
            ("guns", guns),
            ("held_weapons", held_weapons),
            ("secondaries", secondaries),
            ("optics", optics),
            ("aimed_zoom", aimed_zoom),
            ("bullet_weapons", bullet_weapons),
            ("secondary_weapons", secondary_weapons),
            ("aim_punch", aim_punch),
        ):
            if values is not None and len(values) != len(weapons):
                raise ValueError(f"the engagement model needs one of {name} for each agent")
        if team_kill_credit and guns is None and kit_table is None:
            raise ValueError("crediting teammate kills needs guns")
        if drops and guns is None and kit_table is None:
            raise ValueError("drops need guns")
        self.drops, self.spawn_drops = drops, spawn_drops
        self._slot_names = (bullet_weapons, secondary_weapons)
        # The factors on the damage of a bullet to a teammate, outside and inside a spawn zone, and whether the spawn
        # zones of the map's stages are the game's (`mapgen.sim.jaxexplosives.JaxExplosives`).
        self.friendly_factors = (game_settings.friendly_fire_damage, game_settings.friendly_fire_damage_spawn_area)
        self.spawn_areas = spawn_areas
        # Seconds that the attackers had their first guns in hand before the rounds start: the game's freeze.
        self.waited = waited
        # The drawn kits (`mapgen.sim.kit_table`), which the `mapgen.sim.jaxkits.JaxKits` hook before this one deals.
        self.kit_table = kit_table
        if kit_table is not None:
            if guns is not None or kits or secondaries is not None or armour_rounds is not None:
                raise ValueError("drawn kits bring their own guns and armour")
            guns = kit_table.guns[:1] * len(weapons)
        # With it, the hook state counts the teammates each agent's rounds killed (``team_kills``). Off, the
        # state and the step function are those without the count.
        self.team_kill_credit = team_kill_credit
        # With it, the hook state holds ``rounds_fired`` and ``rounds_hit`` (A, running totals of the rounds each agent
        # fired and of those that hit), for the exam recordings. Off, the state and the step function are unchanged.
        self.count_rounds = count_rounds
        self.weapons = tuple(weapons)
        self.held_weapons = self.weapons if held_weapons is None else tuple(held_weapons)
        # The weapon of each row of the gun catalogue; nothing without bullet damage.
        self.gun_names: tuple[str, ...] = (
            _weapons_of(kit_table)
            if kit_table is not None
            else (*(bullet_weapons or ()), *(name for name in secondary_weapons or () if name is not None))
        )
        self._punched, self._recoils = self._punch_tables(aim_punch, () if guns is None else self.gun_names)
        self._sights_seconds = self._sights_table()
        self.params = params
        self.reactions = None if reactions is None else tuple(float(v) for v in reactions)
        self.rate_scales = None if rate_scales is None else tuple(float(v) for v in rate_scales)
        self.guns = None if guns is None else tuple(guns)
        self.optics = ("none",) * len(self.weapons) if optics is None else tuple(optics)
        if kits and guns is None:
            raise ValueError("kits to change to need guns")
        self.kits = tuple(kits)
        if any(g.rack is None for g in (*(guns or ()), *kits)):
            raise ValueError("the engagement model needs guns with a measured rack time")
        self.secondaries = None if secondaries is None else tuple(secondaries)
        self._secondary_rows = self._check_secondaries(guns, bullet_weapons, secondary_weapons)
        # R x A x G damage factors, one row per round: the armour each agent wears in that round, as its factor
        # for each hit group (`mapgen.sim.armour.group_factor`). It lives in the engagement's state
        # (``armour_groups``), so rounds differ.
        self.armour_rounds = armour_rounds
        self.aimed_zoom = None if aimed_zoom is None else tuple(float(v) for v in aimed_zoom)
        self._guns = (
            None
            if self.guns is None
            else _catalogue_guns(kit_table)
            if kit_table is not None
            else gun_tables(self.guns + self.kits + tuple(g for g in self.secondaries or () if g is not None))
        )
        self.ammo_noise = ammo_noise
        # The health-reading switch: with it, the observation holds an estimate (`_health_reading`).
        self.health_noise = health_noise
        # The bullet-damage switch: rounds hit by hitbox and take read health (`mapgen.sim.jaxbullets`).
        self._bullets = self._bullet_model(bullet_weapons, secondary_weapons, theater, suppression=suppression)
        self.suppression = suppression
        # Whether the kill-rate model has a gun with pellets (`_stray`). Without one nobody is hit next to a target, so
        # the loop leaves that rule out. Its guns never change: only an engagement with bullets takes other ones.
        self._sprays = (
            self._guns is not None and self._bullets is None and bool(np.any(np.asarray(self._guns.pellets) > 1))
        )

    def _sights_table(self) -> Any:
        """The seconds to raise and to lower the sights of each gun of the catalogue."""

        def made() -> Any:
            aimed = [sights_of(name) for name in self.gun_names]
            return jnp.asarray([(s.raise_seconds, s.lower_seconds) for s in aimed] or [(0.0, 0.0)], jnp.float32)

        return made() if self.kit_table is None else once(self.kit_table.names, "sights", made)

    def refill(self, table: KitTable, rows: Sequence[int]) -> None:
        """Plays `table`, which holds the catalogue of the old kit table with new guns in `rows` (`kit_table.write`). A
        larger table makes every device table again; a table of the same size changes only those rows, so the compiled
        steps stay."""
        old, self.kit_table = self.kit_table, table
        if old is None or self._guns is None or self._bullets is None:
            raise ValueError("only an engagement with drawn kits takes other ones")
        self.gun_names = _weapons_of(table)
        self._carry = self._slots_array()
        self._sights_seconds = self._sights_table()
        grown = len(old.guns) != len(table.guns)
        if not grown and not len(rows):
            return
        from mapgen.sim.kit_table import of_guns  # noqa: PLC0415 -- the kit table imports this module's hooks

        at = np.asarray(rows, np.int64)
        part = table if grown else of_guns(table, rows)
        self._guns = gun_tables(table.guns) if grown else put_guns(self._guns, table.guns, rows)
        # The bullet model stays the same object: the compiled steps read their inputs off it.
        cycles = [float(g.played_cycle or 0.0) for g in part.guns]
        self._bullets.put_rows(None if grown else at, part.bullets, cycles)
        if self._punched is not None:
            new = self._gun_recoils(tuple(gun.weapon for gun in part.names))

            def put(kept: Any, value: Any) -> Any:
                out = np.array(kept)
                out[at] = np.asarray(value)
                return jnp.asarray(out)

            self._recoils = new if grown else jax.tree.map(put, self._recoils, new)

    def _bullet_model(
        self,
        bullet_weapons: Sequence[str] | None,
        secondary_weapons: Sequence[str | None] | None,
        theater: str,
        *,
        suppression: bool,
    ) -> BulletHits | None:
        """The bullet damage of the guns or of the drawn kits; None with the switch off."""
        guns, kit_table = self.guns, self.kit_table
        if kit_table is not None:
            return BulletHits(
                ("",) * len(self.weapons),
                once(kit_table.names, "cycles", lambda: [float(g.played_cycle or 0.0) for g in kit_table.guns]),
                theater=theater,
                suppression=suppression,
                pellet_slots=[once(kit_table.names, "pellets", kit_table.most_pellets)] * len(self.weapons)
                if self.drops or kit_table.padded
                else kit_table.pellet_slots(),
                rows=kit_table.bullets,
            )
        if bullet_weapons is not None:
            if guns is None or self.kits:
                raise ValueError("bullet damage needs guns and no kits to change to")
            spares = [
                (name, gun)
                for name, gun in zip(secondary_weapons or (), self.secondaries or (), strict=True)
                if gun is not None and name is not None
            ]
            if any(g.cycle is None for g in (*guns, *(gun for _, gun in spares))):
                raise ValueError("bullet damage needs every gun's cycle")
            slots = [
                max(g.pellets, 1 if second is None else second.pellets)
                for g, second in zip(guns, self.secondaries or (None,) * len(guns), strict=True)
            ]
            # The secondaries' damage rows follow the primaries', in the order of their catalogue rows.
            return BulletHits(
                bullet_weapons,
                [float(g.played_cycle or 0.0) for g in guns],
                theater=theater,
                suppression=suppression,
                spare_weapons=[name for name, _ in spares],
                spare_cycles=[float(gun.played_cycle or 0.0) for _, gun in spares],
                # With drops an agent can hold any gun of the batch.
                pellet_slots=[max(slots)] * len(slots) if self.drops else slots,
            )
        if suppression:
            raise ValueError("suppression needs bullet damage")
        return None

    def setup(self, batch: JaxBatch) -> State:
        count = len(batch.agents)
        if len(self.weapons) != count:
            raise ValueError("the engagement model needs one weapon class for each agent")
        p = self.params
        f = jnp.float32
        stances = ["crouch" if spec.gait == "crouch" else "stand" for spec in batch.agents]
        scales = self.rate_scales or (1.0,) * count
        self._rate = jnp.asarray([p.lookup("base_rate", w) * k for w, k in zip(self.weapons, scales, strict=True)], f)
        self._half = jnp.asarray([p.lookup("half_distance", w) for w in self.weapons], f)
        # Without guns the weapon the agent holds still sets how far its rounds reach.
        self._max_range = jnp.asarray([max_range(w) or np.inf for w in self.held_weapons], f)
        if self.aimed_zoom is not None:
            self._half = self._half * jnp.asarray(self.aimed_zoom, f)
        self._shooter = jnp.asarray([p.lookup("shooter_stance", s) for s in stances], f)
        self._target = jnp.asarray([p.lookup("target_stance", s) for s in stances], f)
        # A player in a crouch-only area is crouched there, so it is a crouched target whatever its gait.
        self._crouch_only = jnp.asarray(batch.padded(crouch_only(batch.sim_map), False, (0,)))
        self._crouch_target = jnp.asarray(p.lookup("target_stance", "crouch"), f)
        reactions = self.reactions or (p.reaction_time,) * count
        self._ready_at = jnp.asarray([r - TICK / 2 for r in reactions], f)
        self._place_teams(batch)
        rounds = batch.alive.shape[0]
        own: State = {
            "visible_for": np.zeros((rounds, count, count), dtype=np.float32),
            # The enemies each agent's gunfire has killed, so a commander can credit a group for its members' kills.
            "kills": np.zeros((rounds, count), dtype=np.int32),
            # Who killed each agent in its last death (-1: nobody, or not an enemy's rounds), for the team exam.
            "killer": np.full((rounds, count), -1, dtype=np.int32),
            **self._punch_state(rounds, count),
        }
        own.update(self._armour_state(batch))
        if self.team_kill_credit:
            own["team_kills"] = np.zeros((rounds, count), dtype=np.int32)
        if self.count_rounds:
            own["rounds_fired"] = np.zeros((rounds, count), dtype=np.int32)
            own["rounds_hit"] = np.zeros((rounds, count), dtype=np.int32)
        if self.guns is not None and self._guns is not None:
            own.update(self._spawned_guns(batch, rounds))
        if self.guns is not None and self._guns is not None and self._guns.noise is not None:
            own.update({f"{_NOISE}{k}": v for k, v in noise_state((rounds, count)).items()})
            # What others hear of each agent's gun this tick (`mapgen.sim.soundevents`): its handling, and what its
            # swing hit.
            batch.state["gun_noise"] = np.zeros((rounds, count), np.float32)
            batch.state["melee_noise"] = np.zeros((rounds, count), np.float32)
        if self._bullets is not None:
            own.update(self._bullet_state(batch, self._bullets))
        if self.drops:
            own.update(self._item_state(batch))
        if self.health_noise is not None:
            # The true health last tick (to see a hit) and the seconds since the last hit.
            own["health_prev"] = np.full((rounds, count), FULL_HEALTH, dtype=np.float32)
            own["health_age"] = np.full((rounds, count), NO_HIT_AGO, dtype=np.float32)
        return own

    def _item_state(self, batch: JaxBatch) -> State:
        """An empty world of items, and what the drops and pickups of `_drops` read."""
        rounds, count = batch.state["alive"].shape
        packed, count_areas = batch.sim_map.ray_visibility, len(batch.geometry.ids)
        assert packed is not None
        self._could_see = shared_table(
            batch.sim_map,
            ("could_see", batch.size(count_areas)),
            lambda: batch.padded(could_see(batch.sim_map.visibility, packed), False, (0, 1)),
        )
        self._carry = self._slots_array()
        zone, self._side = spawn_zone_table(batch)
        attacks = np.asarray(batch.team) == batch.sim_map.attacking_team
        # An attacker's own zone in each stage; the bots of the other team drop everything everywhere.
        self._keep_zone = zone & (not self.spawn_drops)
        self._keeps = jnp.asarray(attacks)
        self._most: Any = NO_LIMIT
        if "explosive_count" in batch.state:
            from mapgen.sim.kit_table import most_carried  # noqa: PLC0415 - the kits are read only where needed

            self._most = jnp.asarray(most_carried()[: batch.state["explosive_count"].shape[-1]], jnp.int32)
        batch.state.setdefault("use_press", np.zeros((rounds, count), dtype=bool))
        batch.state["picked_kind"] = np.full((rounds, count), -1, dtype=np.int32)
        if "explosive_count" in batch.state:
            batch.state["grenade_gain"] = np.zeros_like(batch.state["explosive_count"])
        return initial_items(batch.state["alive"])

    def _armour_state(self, batch: JaxBatch) -> State:
        """The armour factors at the start of each round, when the agents wear armour."""
        if self.kit_table is not None:
            if "kit_guns" not in batch.state:
                raise ValueError("drawn kits need the JaxKits hook before the engagement")
            return {"armour_groups": np.asarray(batch.state["kit_armour"], dtype=np.float32)}
        if self.armour_rounds is not None:
            if self.armour_rounds.shape != (*batch.alive.shape, len(bullet_damage.HIT_GROUPS)):
                raise ValueError("the engagement model needs one armour factor for each round, agent and hit group")
            # Level 0's hook reads the same factors: a bot knows what it wears.
            worn = batch.state["worn_armour"] = np.asarray(self.armour_rounds, dtype=np.float32)
            return {"armour_groups": worn}
        return {}

    def _bullet_state(self, batch: JaxBatch, bullets: BulletHits) -> State:
        """The state of the bullet damage and the suppression, with the core entries they publish."""
        rounds, count = batch.alive.shape
        own = self._first_aim(bullets, rounds, count)
        if self.suppression:
            # Published for the policies: each agent's level, 0 to 100.
            batch.state["suppression"] = np.zeros((rounds, count), dtype=np.float32)
            # And who was hit by gunfire in the last tick, so a teammate who sees it can tell.
            batch.state["hit"] = np.zeros((rounds, count), dtype=np.bool_)
            own["suppression_hold"] = np.zeros((rounds, count), dtype=np.float32)
            # The last blast strike already turned into suppression.
            own["blast_seen"] = np.full((rounds, count), -1, dtype=np.int32)
        self._stance = jnp.asarray([2 if spec.gait == "prone" else int(spec.gait == "crouch") for spec in batch.agents])
        return own

    def _place_teams(self, batch: JaxBatch) -> None:
        """Each agent's team and the device tables of `_friendly_factors`."""
        self._team = jnp.asarray(batch.team)
        self._has_mates = len(batch.team) > len(set(np.asarray(batch.team).tolist()))
        self._friendly = jnp.asarray(self.friendly_factors, jnp.float32)
        zone, self._spawn_side = spawn_zone_table(batch)
        self._spawn_zone = zone & self.spawn_areas

    def _check_secondaries(
        self,
        guns: Sequence[Gun] | None,
        bullet_weapons: Sequence[str] | None,
        secondary_weapons: Sequence[str | None] | None,
    ) -> tuple[int, ...]:
        """Checks the secondary guns and returns each agent's catalogue row of its own (-1: it has none), after the
        guns and the kits. With bullet damage, each secondary needs its weapon name (`secondary_weapons`) for its
        damage row."""
        if self.secondaries is None:
            if secondary_weapons is not None:
                raise ValueError("secondary weapon names need secondary guns")
            return ()
        if guns is None or self.kits:
            raise ValueError("secondary guns need guns and no kits to change to")
        if bullet_weapons is not None and (
            secondary_weapons is None
            or any((g is None) != (n is None) for g, n in zip(self.secondaries, secondary_weapons, strict=True))
        ):
            raise ValueError("secondary guns with bullet damage need the weapon name of each secondary")
        if any(g.rack is None for g in self.secondaries if g is not None):
            raise ValueError("the engagement model needs guns with a measured rack time")
        rows = iter(range(len(guns), len(guns) + sum(g is not None for g in self.secondaries)))
        return tuple(-1 if g is None else next(rows) for g in self.secondaries)

    def _spawned_guns(self, batch: JaxBatch, rounds: int) -> State:
        """The state of every gun at the start, which the core state shows too: the policies read it before the first
        tick, and a bot must not believe that its full gun is dry."""
        assert self.guns is not None
        assert self._guns is not None
        state = {_GUN + k: v for k, v in gun_state(self.guns, self._guns, rounds).items()}
        state |= self._listed_guns(batch, rounds)
        stock = np.asarray(batch._stock_viewers)
        if stock.any():
            # The game's own bots do not rack a new gun.
            state[_GUN + "no_rack"] = np.tile(stock, (rounds, 1))
            own = agent_tables(self._guns, state[_GUN + "kit"], None, state[_GUN + "no_rack"])
            state[_GUN + "wait"] = np.array(own.rack, np.float32)
        bots = bot_team(batch.team, batch.sim_map.attacking_team)
        if bots.any():
            # The bot team draws and readies faster, the gun of the spawn too.
            deploy = np.tile(np.where(bots, BOT_DRAW_RATE, 1.0).astype(np.float32), (rounds, 1))
            state[_GUN + "deploy"] = deploy
            state[_GUN + "wait"] = (state[_GUN + "wait"] / deploy).astype(np.float32)
        if self.waited > 0:
            # The attackers' first draw began at the spawn and goes on through the freeze. The whole bot team spawns
            # again when the freeze ends, puppets on it too, so its first draw begins with the round. A round in the
            # middle of a life (`waited` is infinite) has no freeze and no new spawn: every gun is long drawn.
            anew = bots & math.isfinite(self.waited)
            waited = np.where(anew, np.float32(0.0), np.float32(self.waited))
            wait = np.maximum(state[_GUN + "wait"] - waited, np.float32(0.0))
            state[_GUN + "wait"] = wait
            state[_GUN + "racked"] = np.where(anew, state[_GUN + "racked"], wait <= 0)
        held = state[_GUN + "kit"]
        batch.state["gun_row"] = np.array(held, np.int32)
        batch.state["kit_used"] = np.zeros(held.shape, bool)
        batch.state["ammo_estimate"] = state[_GUN + "estimate"].astype(np.float32)
        batch.state["mode_seen"] = np.array(mode_seen(state[_GUN + "fire_mode"], state[_GUN + "changing"]))
        # Gathers on the device: a catalogue of chosen kits has too many rows to bring back.
        batch.state["magazine_size"] = np.array(self._guns.magazine[held], np.int32)
        if _GUN + "hand" in state:
            batch.state["best_gun"] = np.array(state[_GUN + "hand"], np.int32)
            reach = np.zeros(held.shape) if self._guns.melee is None else np.asarray(self._guns.melee[held, 0])
            batch.state["swing_reach"] = reach.astype(np.float32)
        return state

    def _arms(self, g: dict[str, Any], tables: GunTables) -> State:
        """What the scripted and the stock bots read of their weapons (`mapgen.sim.jaxmotor.armed_orders`); nothing
        for agents that never have more than one."""
        if "list_kit" not in g:
            return {}
        assert self._guns is not None
        none = jnp.zeros(g["kit"].shape, jnp.float32)
        return {
            "best_gun": best_gun(self._guns, g),
            "swing_reach": none if tables.melee is None else tables.melee[:, 0],
        }

    def _swings(self, core: State, *, fired: Any, tables: GunTables, target: Any, lines: Any) -> Any:
        """S x J: the health that the knife of agent s takes from agent j this tick, before the armour. The rule is
        level 0's (`mapgen.sim.jaxmotor.melee_hits`, `is_behind`). A swing sweeps its arc, so it meets each player in
        it with a free line (`lines`), a teammate too. An agent whose view no motor turns meets only the one it aims
        at (`target`), and only the back of an agent with such a view is known."""
        reach, damage, bonus = (row[:, None] for row in tables.melee.T)
        at, others = core["positions"], jnp.arange(reach.shape[0])
        aimed = others[None, :] == target[:, None]
        view = jnp.full((reach.shape[0], 2), jnp.nan, jnp.float32) if "view" not in core else core["view"]
        known = jnp.isfinite(view).all(axis=-1)[:, None]
        off = jnp.zeros((*aimed.shape, 2), jnp.float32)
        if "view" in core:
            turned = jax.vmap(lambda one: self._view_error(core, jnp.full_like(target, one)), out_axes=1)(others)
            off = jnp.where(known[..., None], jnp.degrees(turned), 0.0)
        distance = jnp.sqrt(agent_squared_distances(at))
        met = melee_hits(off[..., 0], off[..., 1], distance, reach) & (known | aimed)
        met = (
            met
            & (True if lines is None else lines)
            & core["alive"][None, :]
            & (others[:, None] != others[None, :])
            & ~self._inside_teammate(core)
        )
        yaw = view[:, 0]
        behind_fn = _facade_attr("is_behind", is_behind)
        behind = jax.vmap(lambda a, y: jax.vmap(lambda b, z: behind_fn(a, y, b, z))(at, yaw))(at, yaw)
        taken = damage + jnp.where(behind, bonus, 0.0)
        return jnp.where(fired[:, None] & (reach > 0) & met, taken, 0.0)

    def _listed_guns(self, batch: JaxBatch, rounds: int) -> State:
        """The gun lists at the start of each round (`mapgen.sim.jaxguns.gun_list`), with the first gun of each list in
        hand. Nothing for agents that never have more than one gun."""
        assert self._guns is not None
        if self.kit_table is not None:
            rows = np.asarray(batch.state["kit_guns"], np.int32)
        elif self.secondaries is not None or self.drops:
            count = len(self.weapons)
            rows = np.full((count, LIST_PLACES), -1, np.int32)
            rows[:, 0] = np.arange(count)
            rows[:, 1] = self._secondary_rows or -1
            rows = np.tile(rows, (rounds, 1, 1))
        else:
            return {}
        listed = {k: np.array(v) for k, v in gun_list(self._guns, rows).items()}
        first = np.maximum(np.take_along_axis(rows, listed["hand"][..., None], axis=-1)[..., 0], 0)
        t = agent_tables(self._guns, first)
        state = {
            **listed,
            "kit": first,
            "clip": np.array(t.start_rounds, np.int32),
            "mags": np.array(t.start_mags, np.int32),
            "wait": np.array(t.rack, np.float32),
            "estimate": np.array(t.start_rounds, np.float32),
            "fire_mode": np.array(t.start_mode, np.int32),
        }
        if self.drops:
            state["pack_kit"] = np.full(first.shape, -1, np.int32)
            state["pack_mags"] = np.zeros_like(state["mags"])
        if self.kit_table is None:
            # The guns that the agent gets at a respawn and at a resupply.
            state["issued"] = rows.copy()
        return {_GUN + k: v for k, v in state.items()}

    def _switch_guns(self, g: dict[str, Any], core: State) -> dict[str, Any]:
        """The gun state `g` after this tick's new kits and weapon switches: a fresh agent (respawned or resupplied)
        first gets the guns of its kit, all full, with the first one in hand. A gun it picked up is lost."""
        assert self._guns is not None
        if "list_kit" not in g:
            return g
        alive = core["alive"]
        fresh = alive & (core.get("respawned", False) | core.get("resupplied", False))
        if self.kit_table is None:
            # The gun it asked for replaces its first one.
            asked = fresh & (g["pending"] >= 0)
            g = {**g, "issued": g["issued"].at[:, 0].set(jnp.where(asked, g["pending"], g["issued"][:, 0]))}
        rows = g["issued"] if self.kit_table is None else core["kit_guns"]
        g = deal_guns(self._guns, g, fresh, rows)
        if "pack_kit" in g:
            # A new kit replaces the magazines that the bot carried for a gun it gave away.
            g = {**g, "pack_kit": jnp.where(fresh, -1, g["pack_kit"])}
        to = jnp.where(jnp.asarray(core.get("switch_weapon", False)), next_gun(g), -1)
        if "switch_to" in core:
            to = jnp.where(core["switch_to"] >= 0, core["switch_to"], to)
        may = alive & ~core["round_over"] & ~fresh
        in_zone = core.get("in_spawn_zone", jnp.asarray(False))
        return switch_guns(self._guns, g, jnp.where(may, to, -1), in_zone=in_zone)

    def _kit_used(self, core: State, after: State) -> Any:
        """Which agents a resupply would give rounds or another gun (`mapgen.sim.jaxresupply`)."""
        assert self._guns is not None
        g = {k[len(_GUN) :]: v for k, v in after.items() if k.startswith(_GUN)}
        rows = core["kit_guns"] if self.kit_table is not None else g.get("issued", g["kit"][:, None])
        return kit_used(self._guns, g, rows)

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        core, after = self._fight(batch, core, own, sight=sight, key=key, tick=tick)
        if self.drops:
            core, after = self._drops(batch, core, own, after)
        if self._guns is not None:
            core = {**core, "kit_used": self._kit_used(core, after)}
        if self.health_noise is not None:
            core, reading = self._health_reading(core, own, jax.random.fold_in(key, 3))
            after = {**after, **reading}
        return core, after

    def _drops(self, batch: JaxBatch, core: State, own: State, after: State) -> tuple[State, State]:
        """This tick's drops and pickups (`mapgen.sim.jaxdrops.play_tick`) after the kills, with the gun state the
        fight left and the observed ammunition and magazines made again from it."""
        assert self._guns is not None
        g = {k[len(_GUN) :]: v for k, v in after.items() if k.startswith(_GUN)}
        count = core["alive"].shape[0]
        nades = core.get("explosive_count")
        held = jnp.zeros((count, 1), jnp.int32) if nades is None else nades
        view = core.get("view")
        eyes = jnp.concatenate([core["positions"][:, :2], core["eye_z"][:, None] + EYE_HEIGHT], axis=-1)
        items, g, kept, gained, taken = play_tick(
            {k: v for k, v in own.items() if k.startswith(ITEM)},
            g,
            held,
            positions=core["positions"],
            eyes=eyes,
            view=jnp.full((count, 2), jnp.nan, jnp.float32) if view is None else view,
            alive=core["alive"],
            live=~core["round_over"],
            area=core["area_index"],
            want=core["use_press"],
            draw=self._guns.draw,
            sees_area=batch._vis,
            rules=self._carry_rules(core),
            hull=batch._hull_grid,
            near=self._could_see,
        )
        tables = agent_tables(self._guns, g["kit"], g.get("deploy"), g.get("no_rack"))
        core = {
            **core,
            "picked_kind": taken,
            "ammo_estimate": g["estimate"],
            "mode_seen": mode_seen(g["fire_mode"], g["changing"]),
            "magazines": magazines_carried(tables, g),
            "magazine_size": tables.magazine.astype(jnp.int32),
            "racking": racking_now(g),
            "round_by_round": jnp.asarray(tables.by_round, jnp.bool_),
            "draw_seconds": tables.draw,
            "gun_row": g["kit"],
            **self._arms(g, tables),
        }
        if nades is not None and "grenade_gain" in core:
            # The change of this tick: a dead agent's grenades lie on the ground, so they leave its count.
            core = {**core, "explosive_count": kept + gained, "grenade_gain": kept + gained - nades}
        return core, {**after, **items, **{_GUN + k: v for k, v in g.items()}}

    def _slots_array(self) -> Any:
        def made() -> Any:
            return jnp.asarray(self._gun_slots(), jnp.int32)

        return made() if self.kit_table is None else once(self.kit_table.names, "slots", made)

    def _gun_slots(self) -> list[int]:
        """The slot of each catalogue row."""
        if self.kit_table is not None:
            return self.kit_table.slots.tolist()
        doc = weapon_slots.load()
        first, second = (list(n) if n is not None else [None] * len(self.weapons) for n in self._slot_names)
        seconds = [n for n, g in zip(second, self.secondaries or (), strict=False) if g is not None]
        rows = [(n, PRIMARY) for n in (*first, *(None for _ in self.kits))] + [(n, SECONDARY) for n in seconds]
        return [
            GUN_SLOTS.index(weapon_slots.slot_of(doc, n)) if n is not None and n in doc["weapons"] else slot
            for n, slot in rows
        ]

    def _carry_rules(self, core: State) -> CarryRules:
        """What each agent can hold now, and who drops nothing if it is dead."""
        assert self._guns is not None
        count = len(self.weapons)
        if self.kit_table is None:
            capacity = jnp.full((count, len(GUN_SLOTS)), weapon_slots.BASE_CAPACITY, jnp.int32)
            explosives = jnp.full(count, NO_LIMIT, jnp.int32)
        else:
            capacity, explosives = core["kit_capacity"][:, : len(GUN_SLOTS)], core["kit_capacity"][:, -1]
        return CarryRules(
            slot=self._carry,
            fits=self._guns.fits,
            chamber=self._guns.chamber,
            start_mode=self._guns.start_mode,
            capacity=capacity,
            explosives=explosives,
            keeps=self._keeps & in_own_spawn_zone(self._keep_zone, self._side, core),
            most=self._most,
        )

    def _health_reading(self, core: State, own: State, key: Any) -> tuple[State, State]:
        """What each player knows of its health: in ``health_age`` the seconds since its last hit, which the
        observation shows only while the hit flash lasts. The flash does not depend on the size of the hit."""
        del key
        true, alive = core["health"], core["alive"]
        hit = (true < own["health_prev"]) & alive
        fresh = (true > own["health_prev"]) | ~alive
        age = jnp.where(hit, TICK, jnp.minimum(own["health_age"] + TICK, NO_HIT_AGO))
        age = jnp.where(fresh & ~hit, NO_HIT_AGO, age)
        reading = {"health_prev": true, "health_age": age}
        return core, reading

    def _fight(  # noqa: PLR0912, PLR0915
        self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any
    ) -> tuple[State, State]:
        own = self._worn(core, own)
        # A new life has no sighting from the old one, on either side of it.
        reborn = jnp.asarray(core.get("respawned", jnp.zeros(core["alive"].shape, bool)))
        seen_for = jnp.where(reborn[:, None] | reborn[None, :], 0.0, own["visible_for"])
        visible_for = jnp.where(sight, seen_for + TICK, 0.0)
        # The rounds leave from the places after this tick's moves, so a hit needs an open line there.
        lines = batch.shot_lines(core)
        ready = sight & lines & (visible_for >= self._ready_at[:, None])
        squared = agent_squared_distances(core["positions"])
        has, nearest, walls = self._triggers(batch, core, own, ready, lines=lines, squared=squared)
        # The square root of the one distance each shooter's rate needs, not of the whole matrix.
        d = jnp.sqrt(jnp.take_along_axis(squared, nearest[:, None], axis=1)[:, 0])
        target = jnp.where(self._crouch_only[core["area_index"]], self._crouch_target, self._target)
        rate = self._rate * self._shooter * target[nearest] / (1 + (d / self._half) ** 2)
        if "armour_groups" in own:
            # The factor of the group the shooter aims at.
            aimed = self._aim_group(core, own)
            aimed = jnp.where(aimed == bullet_hits.CENTRE_LINE, bullet_damage.HIT_GROUPS.index("stomach"), aimed)
            rate = rate * own["armour_groups"][nearest, aimed]
        # A blinded shooter aims worse by its flash strength.
        blind = (
            blind_strength(jnp, _flash_peak(core), core["blind_from"], core["blind_ticks"], tick)
            if "blind_peak" in core
            else None
        )
        if blind is not None:
            rate = rate * (1.0 - blind)
        after: State = {"visible_for": visible_for}
        if "armour_groups" in own:
            after["armour_groups"] = own["armour_groups"]
        count = len(self.weapons)
        if self._guns is None:
            exposure = jnp.full(len(self.weapons), TICK, jnp.float32)
            rate = jnp.where(d <= self._max_range, rate, 0.0)
        else:
            held = {k[len(_GUN) :]: v for k, v in own.items() if k.startswith(_GUN)}
            guns = gun_tick(
                self._guns,
                self._switch_guns(held, core),
                alive=core["alive"],
                respawned=core.get("respawned", False),
                resupplied=core.get("resupplied", False),
                aiming=has & ~core["round_over"],
                live=~core["round_over"],
                tick=tick,
                target=nearest,
                # The error stream is its own, so the kill rolls do not change with the noise.
                key=jax.random.fold_in(key, 2),
                noise=self.ammo_noise,
                noise_scale=habits.of(core, "ammo_error"),
                # A switch ends the old gun's reload in this tick: the press was not for the new gun.
                # Nor was it for the new gun of a bot that respawns in this tick: it asked for its old gun.
                reload_request=jnp.asarray(core.get("reload_request", False)) & (held["kind"] == NO_RELOAD) & ~reborn,
                burst=core.get("fire_burst", False),
                semi=core.get("fire_semi", False),
                cancel_reload=core.get("reload_cancel", False),
                hands_free_at=core.get("hands_free_at"),
                on_ladder=core.get("on_ladder"),
                bipod_down=core.get("bipod_down"),
                bipod_changed=core.get("bipod_changed", False),
                aim_held=core.get("aim_held", False),
                bipod_left=core.get("bipod_left", 0.0),
            )
            tables = agent_tables(self._guns, guns["kit"], guns.get("deploy"), guns.get("no_rack"))
            core = {
                **core,
                "ammo_estimate": guns["estimate"],
                "mode_seen": mode_seen(guns["fire_mode"], guns["changing"]),
                "magazines": magazines_carried(tables, guns),
                "magazine_size": tables.magazine.astype(jnp.int32),
                "racking": racking_now(guns),
                "reloading": guns["kind"] != NO_RELOAD,
                "round_by_round": jnp.asarray(tables.by_round, jnp.bool_),
                "draw_seconds": tables.draw,
                "siderail_kind": weaponlights.siderail_kind(tables),
                "gun_length": tables.length,
                "gun_row": guns["kit"],
                **self._arms(guns, tables),
            }
            core |= {"sights_seconds": self._sights_seconds[guns["kit"]]} if "sights_seconds" in core else {}
            if f"{_NOISE}phase" in own:
                core["gun_noise"], clock = gun_noise(
                    tables,
                    held,
                    guns,
                    {k[len(_NOISE) :]: v for k, v in own.items() if k.startswith(_NOISE)},
                    alive=core["alive"],
                    fresh=reborn | jnp.asarray(core.get("resupplied", False)),
                    aiming=has & ~core["round_over"],
                    bipod_down=core.get("bipod_down"),
                )
                after.update({_NOISE + k: v for k, v in clock.items()})
            on = core["siderail_order"] & (core["siderail_kind"] != weaponlights.NONE)
            core["siderail_on"] = on & core["alive"] & ~core["round_over"]
            after.update({_GUN + k: v for k, v in guns.items()})
            has = has | self._swinging(core, tables, ready)
            has = has & (guns["shots"] > 0)
            exposure = guns["shots"].astype(jnp.float32) * tables.cycle
            rate = jnp.where(d <= tables.cutoff, rate, 0.0)
        in_line = jnp.take_along_axis(ready, nearest[:, None], axis=1)[:, 0]
        hurtable = unshielded(core)
        chance = jnp.where(has & in_line & hurtable[nearest], 1 - jnp.exp(-rate * exposure), 0.0)
        shot = has & (jax.random.uniform(key, (len(self.weapons),)) < chance) & ~core["round_over"]
        hits = jnp.zeros(len(self.weapons), bool).at[nearest].max(shot)
        reached = shot[:, None] & (jnp.arange(count)[None, :] == nearest[:, None])
        # A swing of a knife is no shot: nobody hears it or sees a flash, and it has no recoil.
        shoots = has if self._guns is None or tables.melee is None else has & (tables.melee[:, 0] <= 0)
        core = {**core, "fired_at": jnp.where(shoots & ~core["round_over"], nearest, -1).astype(jnp.int32)}
        if self._guns is not None:
            offset = jnp.maximum(guns["shot_at"] - (jnp.asarray(tick) - 1).astype(jnp.float32) * TICK, 0.0)
            core = {
                **core,
                "shots_fired": jnp.where(shoots & ~core["round_over"], guns["shots"], 0).astype(jnp.int32),
                "shot_offset": jnp.where(shoots, offset, 0.0),
                "shot_silenced": jnp.asarray(tables.silenced, jnp.bool_),
                "shot_db": tables.shot_db,
                "shot_tracer": draws_line(tables.tracer, guns["clip"], guns["shots"]),
            }
            core = batch._shots_break(core, jnp.where(core["shots_fired"] > 0, core["fired_at"], -1), tables.cutoff)
        landed = shot.astype(jnp.int32)
        if self._bullets is not None:
            facing = self._facing(core, own, sight)
            after["facing"], after["facing_from"] = facing, core["positions"]
            core, hits, reached, struck_by = self._bullet_hits(
                core,
                own,
                key=key,
                guns=guns,
                tables=tables,
                has=has,
                target=nearest,
                distance=d,
                blind=blind,
                walls=walls,
                lines=lines,
                facing=facing,
                values=batch.play_values,
            )
            after["aim_group"] = own["aim_group"]
            gained, landed = struck_by.gained, struck_by.landed
            # A shooter that died first keeps the rounds it did not fire: its gun lies on the ground with them.
            unfired = jnp.where(shoots & ~core["round_over"], guns["shots"], 0) - struck_by.fired
            for part in ("clip", "estimate"):
                after[_GUN + part] = guns[part] + unfired.astype(guns[part].dtype)
            if gained is not None:
                # A dead agent starts again at 0 when it respawns.
                alive = core["alive"]
                kept = alive & ~reborn
                # A blast that struck an agent since this hook last looked suppresses it, whichever hook ran first.
                struck = core["blast_strike_tick"] if "blast_strike_tick" in core else own["blast_seen"]
                level, after["suppression_hold"] = jaxsuppression.step(
                    jnp.where(kept, core["suppression"], 0.0),
                    jnp.where(kept, own["suppression_hold"], 0.0),
                    jnp.where(alive, gained, 0.0),
                    TICK,
                    blast=jnp.where(alive & (struck > own["blast_seen"]), core["blast_rise"], 0.0)
                    if "blast_rise" in core
                    else None,
                )
                after["blast_seen"] = jnp.maximum(own["blast_seen"], struck)
                core = {**core, "suppression": level}
        if self.count_rounds:
            fired_now = core["shots_fired"] if self._guns is not None else landed
            after.update(self._round_totals(own, fired_now, landed))
        if self._sprays:
            # The kill-rate model has no bullets, so it needs a rule for the enemies next to the target. With bullets,
            # each pellet lands where it goes.
            strays = self._stray(
                core,
                sight & lines,
                key,
                tables=tables,
                squared=squared,
                target=target,
                nearest=nearest,
                d=d,
                exposure=exposure,
            )
            reached = reached | ((has & ~core["round_over"])[:, None] & strays & hurtable[None, :])
            hits = reached.any(axis=0)
        alive = core["alive"] & ~hits
        if self._bullets is None:
            killed = self._killers(reached, core["alive"] & ~alive, jax.random.fold_in(key, CREDIT_STREAM))
        else:
            # The shooter of the round that took the last health.
            killed = (jnp.arange(count)[:, None] == struck_by.killer[None, :]) & (core["alive"] & ~alive)[None, :]
        counts, friendly_kills = self._kill_counts(own, killed, core["alive"], alive)
        if "supply_score" in core:
            died = core["alive"] & ~alive
            bill = {
                **supply.owed(core),
                "dealt": jnp.where(killed, FULL_HEALTH, 0.0) if self._bullets is None else struck_by.dealt,
                "killer": jnp.where(died & killed.any(axis=0), jnp.argmax(killed, axis=0), -1).astype(jnp.int32),
            }
            core = supply.hit(core, self._team, bill, tick)
        after.update(counts)
        if "killed_by" in core:
            core = {**core, "killed_by": counts["killer"]}
        if self._bullets is not None:
            core = {**self._publish_hits(core), "health": jnp.where(alive, core["health"], 0.0)}
            if "blast_hit_tick" in core:
                core = self._mark_gunfire_hits(core, reached, tick)
        fought = {
            **core,
            "alive": alive,
            "friendly_kills": core["friendly_kills"] + friendly_kills,
            "reached": reached,
            "shot_end": self._shot_end(batch, core, nearest, reached),
        }
        return self._punch(fought, own, after, key), after

    @staticmethod
    def _killers(reached: Any, died: Any, key: Any) -> Any:
        """S x J: the shooter that killed each player in `died` (J), one of those whose rounds reached it
        (`reached`, S x J). Rounds that hit in one tick have no order here, so each of those shooters is as
        likely."""
        draws = jnp.where(reached, jax.random.uniform(key, reached.shape, minval=1e-6), 0.0)
        first = jnp.argmax(draws, axis=0)
        return reached & died[None, :] & (jnp.arange(reached.shape[0])[:, None] == first[None, :])

    def _shot_end(self, batch: JaxBatch, core: State, target: Any, reached: Any) -> Any:
        """A x 3: where each agent's rounds end (``shot_end``): at the nearest player they reached (`reached`, S x J),
        else at the first wall on their line."""
        line = self._shot_line(core, target)
        away = jnp.where(reached, agent_squared_distances(core["positions"]), jnp.inf)
        hit = core["positions"][jnp.argmin(away, axis=1)]
        return jnp.where(reached.any(axis=1)[:, None], hit, batch.shot_end(core, target, line))

    @staticmethod
    def _punch_tables(aim_punch: Sequence[bool] | None, guns: Sequence[str]) -> tuple[Any, Any]:
        """Which agents stand for the game's own bots, and the recoil of each gun of the catalogue. Only the bullets of
        those bots follow the aim punch of their earlier rounds. None and None without such a bot."""
        if aim_punch is None or not any(aim_punch):
            return None, None
        if not guns:
            raise ValueError("the aim punch needs guns and `bullet_weapons`")
        recoils = once(guns, "bot recoils", lambda: JaxEngagement._gun_recoils(guns))
        return jnp.asarray(np.asarray(aim_punch, bool)), recoils

    @staticmethod
    def _gun_recoils(guns: Sequence[str]) -> Any:
        """The recoil of each gun in the hands of one of the game's own bots."""
        # An empty hand, a launcher and a knife fire no bullets, so the recoil in their rows never plays.
        rows = weapon_stats.load()["weapons"]
        known = [w for w, row in rows.items() if row["class"] != weapon_stats.MELEE_CLASS]
        names = [w if w in known else min(known) for w in guns]
        row = {w: i for i, w in enumerate(dict.fromkeys(names))}
        at = np.asarray([row[w] for w in names], np.int64)
        return jax.tree.map(
            lambda *each: jnp.asarray(np.stack([np.asarray(r) for r in each])[at]),
            *(weapon_stats.bot_recoil(w) for w in row),
        )

    def _punch_state(self, rounds: int, count: int) -> State:
        """The aim punch of agents that have not fired."""
        if self._punched is None:
            return {}
        start = level0recoil.initial(count)._asdict()
        return {f"punch.{name}": np.tile(np.asarray(v), (rounds,) + (1,) * v.ndim) for name, v in start.items()}

    def _punch(self, core: State, own: State, after: State, key: Any) -> State:
        """The core with the aim punch that the rounds of this tick leave to the next ones of the game's own bots. The
        punch's state goes into `after`; a dead bot starts again without one."""
        if self._punched is None:
            return core
        old, tables, keys, crouched, prone, up = self._punch_inputs(core, own, key)
        new, turned = jax.vmap(
            lambda table, state, shots, k, down, flat, aimed: level0recoil.after_shots(
                table, state, shots, k, TICK, crouched=down & ~flat, prone=flat, aimed=aimed
            )
        )(
            tables,
            old,
            core["shots_fired"],
            keys,
            crouched,
            prone,
            up,
        )
        fresh = level0recoil.initial(len(self.weapons))
        for name, value, start in zip(level0recoil.RecoilState._fields, new, fresh, strict=True):
            lives = core["alive"].reshape(-1, *(1,) * (value.ndim - 1))
            after[f"punch.{name}"] = jnp.where(lives, value, start)
        core = {**core, "aim_punch": jnp.where(self._punched, after["punch.pitch"], 0.0)}
        if "kick_ahead" not in core:
            return core
        # A bot turns its view back between two rounds. While it holds its trigger the kick of the last tick is left.
        part = core["bot_view_kick"]
        share = jnp.stack([jnp.ones_like(part), part], axis=1)
        fires = self._punched & core["alive"] & (core["shots_fired"] > 0)
        left = level0recoil.last_turn(self._recoils.cycle[core["gun_row"]])[:, None] * after["punch.kick"] * share
        climb = jnp.where(self._punched & core["alive"], turned[:, 1] * part, 0.0)
        return {
            **core,
            "kick_ahead": jnp.where(self._punched[:, None], jnp.where(fires[:, None], left, 0.0), core["kick_ahead"]),
            "view_climb": climb.astype(jnp.float32),
        }

    def _punch_inputs(self, core: State, own: State, key: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """What the recoil of the game's own bots reads in this tick: the state before its rounds, the gun in each
        hand, the keys of the kicks, and who crouches, lies and has the sights how far up."""
        old = level0recoil.RecoilState(*(own[f"punch.{name}"] for name in level0recoil.RecoilState._fields))
        tables = jax.tree.map(lambda leaf: leaf[core["gun_row"]], self._recoils)
        keys = jax.random.split(jax.random.fold_in(key, 3), len(self.weapons))
        nobody = jnp.zeros(len(self.weapons), jnp.bool_)
        crouched, prone = core.get("crouched", nobody), core.get("prone", nobody)
        # Without the sights in play these bots stand for the game's, which fire with theirs up at every range.
        up = core.get("sights", jnp.ones(len(self.weapons), jnp.float32))
        return old, tables, keys, crouched, prone, up

    def _kicks_between(self, core: State, own: State, key: Any) -> Any:
        """A x K x 2 (degrees), or None: what the rounds before it in this tick add to each round's direction. A level
        0 learner's come from `mapgen.sim.level0hook`; the game's own bots take the aim punch too
        (`mapgen.sim.level0recoil.bot_kick_between`)."""
        between = core.get("kick_between")
        # Without a motor's view no round takes a punch (`_view_error`).
        if self._punched is None or between is None or "view" not in core:
            return between
        old, tables, keys, crouched, prone, up = self._punch_inputs(core, own, key)
        share = core.get("bot_view_kick", jnp.full(len(self.weapons), level0recoil.BOT_VIEW_KICK[1]))
        mine = jax.vmap(
            lambda table, state, k, part, down, flat, aimed: level0recoil.bot_kick_between(
                table, state, k, between.shape[1], part, crouched=down & ~flat, prone=flat, aimed=aimed
            )
        )(tables, old, keys, share, crouched, prone, up)
        return jnp.where(self._punched[:, None, None], mine, between)

    @staticmethod
    def _mark_gunfire_hits(core: State, hit: Any, tick: Any) -> State:
        """Records where a round that hit an agent came from, in the place a blast's source goes
        (``blast_from``, ``blast_hit_tick``), so the damage mark has a side for gunfire too. `hit` (S x J) is
        which shooter's rounds hit which agent; with several shooters the lowest-numbered one counts. Only the
        place is kept, never who it was."""
        struck = hit.any(axis=0) & core["alive"]
        shooter = jnp.argmax(hit, axis=0)
        return {
            **core,
            "blast_from": jnp.where(struck[:, None], core["positions"][shooter], core["blast_from"]),
            "blast_hit_tick": jnp.where(struck, tick, core["blast_hit_tick"]),
        }

    @staticmethod
    def _round_totals(own: State, fired: Any, landed: Any) -> State:
        """The running totals of the rounds each agent fired and of those that hit."""
        return {
            "rounds_fired": own["rounds_fired"] + fired.astype(jnp.int32),
            "rounds_hit": own["rounds_hit"] + landed.astype(jnp.int32),
        }

    @staticmethod
    def _first_aim(bullets: BulletHits, rounds: int, count: int) -> dict[str, Any]:
        """What the bullets keep of each agent, before the first tick: the hit group it aims at
        (`mapgen.sim.bullet_damage.HIT_GROUPS`; a policy may write it), which way it faces with no motor (radians) and
        where it stood last tick (`_facing`)."""
        return {
            "aim_group": bullets.initial_aim(rounds, count),
            "facing": np.zeros((rounds, count), dtype=np.float32),
            "facing_from": np.full((rounds, count, 3), np.nan, dtype=np.float32),
        }

    @staticmethod
    def _facing(core: State, own: State, sight: Any) -> Any:
        """The yaw (A, radians) each agent's body faces. A bot its own motor drives publishes it (``body_yaw``). Any
        other faces the nearest enemy it sees, else the way it last moved."""
        stand_in = stand_in_yaw(jnp, own["facing"], own["facing_from"], core["positions"], sight)
        if "body_yaw" not in core:
            return stand_in
        return jnp.where(jnp.isnan(core["body_yaw"]), stand_in, jnp.radians(core["body_yaw"]))

    def _bullet_hits(
        self,
        core: State,
        own: State,
        *,
        key: Any,
        guns: State,
        tables: GunTables,
        has: Any,
        target: Any,
        distance: Any,
        walls: Any,
        lines: Any = None,
        blind: Any = None,
        facing: Any = None,
        values: settings.PlayValues = settings.GAME_VALUES,
    ) -> tuple[State, Any, Any, Hits]:
        """The switch's hits: each round takes read health from the players on its line that it can reach (`walls`,
        A x A: `JaxBatch.shot_walls`), a teammate too; a player at 0 dies. Gives the core with the new health, who died
        (A), which shooter's rounds hurt which agent (A x A) and the `Hits` of the tick. The rounds of a tick play in
        their order, so a player that an earlier round killed fires no more, and swings no knife. `lines` (A x A, or
        None for no wall) are the free lines that a swing needs. `facing` (A, radians) is the way each agent's body
        faces."""
        assert self._bullets is not None
        fired = has & ~core["round_over"]
        crouched = self._crouch_only[core["area_index"]]
        stance = jnp.where(crouched & (self._stance == 0), 1, self._stance)
        if "crouched" in core:
            # The stance a level 0 carries out (`mapgen.sim.level0hook.Level0Hook`).
            stance = jnp.where(core["crouched"] & (stance == 0), 1, stance)
        if "prone" in core:
            stance = jnp.where(core["prone"], STANCES.index("prone"), stance)
        aim_group = self._aim_group(core, own)
        swings = jnp.zeros(fired.shape, jnp.bool_) if tables.melee is None else tables.melee[:, 0] > 0
        # Nobody else can hurt a player under spawn protection.
        friendly = self._friendly_factors(core) * unshielded(core)[None, :]
        mates = self._team[:, None] == self._team[None, :]
        cuts = None
        if tables.melee is not None:
            cuts = self._swings(core, fired=fired, tables=tables, target=target, lines=lines)
            if "melee_noise" in core:
                core = {**core, "melee_noise": jnp.where((cuts > 0.0).any(axis=1), tables.hit_noise, 0.0)}
            cuts = cuts * friendly
            if "armour_groups" in own:
                cuts = cuts * own["armour_groups"][None, :, bullet_damage.HIT_GROUPS.index("chest")]
        between = self._kicks_between(core, own, key)
        hits = self._bullets.tick(
            key=key,
            shots=jnp.where(fired & ~swings, guns["shots"], 0),
            target=target,
            distance=distance,
            stance=stance,
            aim_group=aim_group,
            spread_tan=tables.spread_tan,
            spread_pitch=tables.spread_pitch,
            pellets=tables.pellets,
            blind=blind,
            view_error=self._view_error(core, target),
            armour=own.get("armour_groups"),
            positions=core["positions"],
            bodies=jnp.isfinite(walls) & ~self._inside_teammate(core),
            walls=walls,
            friendly=friendly,
            mates=mates,
            facing=facing,
            # The rounds are those of the gun in hand: from the kit, after a switch or picked up.
            weapon_rows=guns["kit"],
            kicks=None if between is None else jnp.radians(between),
            health=core["health"],
            first_at=guns["shot_at"],
            cycle=tables.cycle,
            cuts=cuts,
        )
        if "bullet_punch" in core:
            core = {**core, "bullet_punch": hits.punch}
        health = jnp.maximum(core["health"] - hits.lost, 0.0)
        hurt, in_head = health < core["health"], hits.group == bullet_damage.HIT_GROUPS.index("head")
        core = {
            **core,
            "pain_head": hurt & in_head,
            "pain_bullet": hurt & (hits.group >= 0) & ~in_head,
            "pain_blow": hurt & (hits.group < 0),
        }
        if "slowed" in core:
            # A bullet slows the bot it hits, also when its armour stops the damage.
            core = {**core, "slowed": speedfactors.after_hit(core["slowed"], hits.group, values)}
        if self.suppression:
            core = {**core, "wounded": health < core["health"]}
        died = core["alive"] & (health <= 0.0)
        # Nobody sees or hears the shot of a player that died before it.
        silent = (hits.fired == 0) & (guns["shots"] > 0)
        nothing = {"fired_at": -1, "shot_tracer": False}
        shown = {name: jnp.where(silent, none, core[name]) for name, none in nothing.items() if name in core}
        return {**core, **shown, "health": health, "shots_fired": hits.fired}, died, hits.dealt > 0.0, hits

    def _inside_teammate(self, core: State) -> Any:
        """A x A: the teammates whose hull overlaps the shooter's. In the game two players never overlap, so a round
        never starts inside a teammate. Bots of a world without motors all stand on the middle of their area."""
        apart = jnp.abs(core["positions"][:, None, :2] - core["positions"][None, :, :2]).max(axis=-1)
        return (self._team[:, None] == self._team[None, :]) & (apart < 2 * HULL_HALF_WIDTH)

    def _triggers(
        self, batch: JaxBatch, core: State, own: State, ready: Any, *, lines: Any, squared: Any
    ) -> tuple[Any, Any, Any]:
        """Who holds the trigger this tick (A), the agent each one's line of fire goes to or passes nearest (A), and the
        power the walls before each agent take from a round (A x A: `JaxBatch.shot_walls`).

        A scripted or stock agent fires at the nearest enemy that it has seen for its reaction time (`ready`, A x A). An
        agent whose level 0 pulls the trigger (``own_trigger``, `mapgen.sim.level0hook.Level0Hook`) fires whenever it
        does, along its view, with or without an enemy there. A teammate in the way holds the fire
        (`_mate_in_line`)."""
        # A player on a ladder, with the eyes under water or too long in the enemy's spawn area cannot fire, and an
        # agent whose level 0 holds its fire fires no round.
        free = ~core["climbing"] & (core["under_water"] == 0.0) & ~core.get("fire_hold", jnp.asarray(False))
        free = free & ~core.get("weapon_locked", jnp.asarray(False))
        nearest = jnp.argmin(jnp.where(ready, squared, jnp.inf), axis=1)
        has = ready.any(axis=1) & free
        pulls = core.get("own_trigger", jnp.zeros_like(has))
        has = jnp.where(pulls, core["alive"] & free, has)
        if self._bullets is not None and self._has_mates and "motor_driven" in core:
            # Without the bullet damage a shot reaches no one but its target, and its hit rate is a fitted one.
            has = has & ~self._mate_in_line(batch, core, own, nearest, lines)
        if "own_trigger" not in core and not batch.reads_walls:
            # Nobody asks how far a player is off a line of fire, which costs a root for each pair of players.
            return has, nearest, jnp.where(lines, 0.0, jnp.inf)
        off = self._off_line(core, nearest)
        walls = batch.shot_walls(core, lines, jnp.where(has[:, None], off, jnp.inf))
        # Any player when a round of the agent can reach none.
        return has, jnp.where(pulls, jnp.argmin(off + jnp.where(jnp.isfinite(walls), 0.0, 1e6), axis=1), nearest), walls

    def _mate_in_line(self, batch: JaxBatch, core: State, own: State, nearest: Any, lines: Any) -> Any:
        """Who has a teammate in its line of fire (A), as the places are after the moves of the tick.

        One of our bots, scripted or learned, plays the check of the plugin that drives it in the game: a teammate
        whose feet, eyes or the point between come within `HOLD_RADIUS` (`HOLD_RADIUS_SHOTGUN` with pellets) of the
        line from its eye to its target, or of the way its rounds leave, as far as the target. A bot that aims at no
        enemy it has an open line to is not checked. A bot of the game has the library's one thin line to its target,
        which passes enemies and stops at the body of a teammate.

        A teammate behind a wall, and one whose body overlaps the shooter's (no round hits it), are not in the way."""
        same = self._team[:, None] == self._team[None, :]
        eyes = batch._eyes(core)
        toward = eyes[None, :, :] - eyes[:, None, :]
        yaw, pitch = jnp.radians(self._shot_line(core, nearest)).T
        level = jnp.cos(pitch)
        leaves = jnp.stack([level * jnp.cos(yaw), level * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
        along = jnp.sum(toward * leaves[:, None], axis=-1)
        # A bot that pulls its own trigger names no target here: it is the enemy closest to its line. The squared cosine
        # of the angle keeps the root of the whole matrix away.
        cosine = along * jnp.abs(along) / jnp.maximum(jnp.sum(toward**2, axis=-1), 1.0)
        cosine = jnp.where(~same & lines, cosine, -1.0)
        pulls = core.get("own_trigger", jnp.zeros(nearest.shape, jnp.bool_))
        target = jnp.where(pulls, jnp.argmax(cosine, axis=1), nearest)
        shooter = jnp.arange(nearest.shape[0])
        aims = ~pulls | (cosine[shooter, target] > jnp.cos(jnp.radians(HOLD_CONE)) ** 2)
        length = jnp.maximum(along[shooter, target], 0.0)
        ends = jnp.stack([toward[shooter, target], leaves * length[:, None]])  # 2 x A x 3
        miss = bodies_beside_lines(core["positions"], eyes, eyes, ends)  # 2 x A x A
        radius = jnp.full(nearest.shape, HOLD_RADIUS, jnp.float32)
        if self._guns is not None:
            radius = jnp.where(self._guns.pellets[own[_GUN + "kit"]] > 1, HOLD_RADIUS_SHOTGUN, radius)
        near = miss < radius[:, None] ** 2
        blocks = near.any(axis=0)
        if self._punched is not None:
            blocks = jnp.where(self._punched[:, None], miss[0] < BODY_RADIUS**2, blocks)
        return aims & (blocks & same & lines & ~self._inside_teammate(core)).any(axis=1)

    @staticmethod
    def _swinging(core: State, tables: GunTables, ready: Any) -> Any:
        """Who may hit with a swing under way (A), also when the bot let go of the trigger. `ready` is that of
        `_triggers`."""
        if tables.melee is None:
            return jnp.bool_(False)
        aims = ready.any(axis=1) | core.get("own_trigger", jnp.bool_(False))
        free = ~core["climbing"] & (core["under_water"] == 0.0) & ~core.get("weapon_locked", jnp.asarray(False))
        return aims & free & core["alive"] & (tables.melee[:, 0] > 0)

    def _kill_counts(self, own: State, killed: Any, before: Any, after: Any) -> tuple[State, Any]:
        """The new ``kills``, ``killer`` and (with the count on) ``team_kills``, and how many players a teammate killed:
        `killed` (S x J) is who killed whom, `before` and `after` (A) who lived before and after."""
        enemy = self._team[:, None] != self._team[None, :]
        counts: State = {
            "kills": own["kills"] + (killed & enemy).sum(axis=1).astype(jnp.int32),
            "killer": self._killer_of(killed & enemy, before, after, own["killer"]),
        }
        if self.team_kill_credit:
            counts["team_kills"] = own["team_kills"] + (killed & ~enemy).sum(axis=1).astype(jnp.int32)
        return counts, (killed & ~enemy).sum().astype(jnp.int32)

    def _friendly_factors(self, core: State) -> Any:
        """S x J: the factor on the damage of shooter s's rounds to agent j (`jaxresupply.friendly_factor`)."""
        in_spawn = in_own_spawn_zone(self._spawn_zone, self._spawn_side, core)
        return jax.vmap(lambda shooter: friendly_factor(self._team, in_spawn, self._friendly, shooter))(
            jnp.arange(self._team.shape[0])
        )

    @staticmethod
    def _aim_group(core: State, own: State) -> Any:
        """The hit group each agent aims at (A): a learned agent's own aim output wins over the default chest. Without
        a bullet model (no ``aim_group`` in `own`), the chest."""
        if "aim_group" not in own:
            return jnp.full(core["health"].shape, bullet_damage.HIT_GROUPS.index("chest"), jnp.int32)
        asked = core.get("aim_request")
        return own["aim_group"] if asked is None else jnp.where(asked >= 0, asked, own["aim_group"])

    @staticmethod
    def _view_error(core: State, target: Any) -> Any:
        """A x 2: how far, in radians, the rounds of each agent its motor turns (``view`` in the core state, NaN for
        the others) is off the line to its target, in yaw and pitch, measured as the motor aims (from the agent's
        position to the target's, or from a leaning agent's shot start, ``shot_from``); None when no motor turns a
        view."""
        if "view" not in core:
            return None
        view = JaxEngagement._leaves(core)
        line = core["positions"][target] - core.get("shot_from", core["positions"])
        yaw = jnp.degrees(jnp.arctan2(line[:, 1], line[:, 0]))
        pitch = jnp.degrees(jnp.arctan2(line[:, 2], jnp.hypot(line[:, 0], line[:, 1])))
        error = view - jnp.stack([yaw, pitch], axis=-1)
        return jnp.radians((error + 180.0) % 360.0 - 180.0)

    def _publish_hits(self, core: State) -> State:
        """With suppression on, the core with ``hit`` (A): the living agents that a round wounded or killed this
        tick, ``wounded`` (from `_bullet_hits`)."""
        if not self.suppression:
            return core
        others = {name: value for name, value in core.items() if name != "wounded"}
        return {**others, "hit": core["alive"] & core["wounded"] & ~core["round_over"]}

    @staticmethod
    def _killer_of(killed: Any, before: Any, after: Any, previous: Any) -> Any:
        """The enemy that made each agent's last death (A), from `killed` (S x J, `_killers` without the teammates). An
        agent that died of anything else has -1; a living agent has -1 too, so a respawned one that dies to a blast,
        fire or a fall does not keep its old killer; a dead agent keeps `previous`."""
        killer = jnp.where(killed.any(axis=0), jnp.argmax(killed, axis=0), -1).astype(jnp.int32)
        return jnp.where(before & ~after, killer, jnp.where(after, -1, previous)).astype(jnp.int32)

    def _worn(self, core: State, own: State) -> State:
        """`own` with the armour of each agent's kit of this life, when the kits are drawn."""
        return own if self.kit_table is None else {**own, "armour_groups": core["kit_armour"]}

    @staticmethod
    def _leaves(core: State) -> Any:
        """A x 2: the yaw and pitch (degrees) by which the rounds of each agent its motor turns leave (NaN for the
        others): its view with its aim error, the rest of the last round's kick, which turns the view before the next
        round leaves, and a stock bot's aim punch by its earlier rounds."""
        view = core["view"] + core.get("shot_error", 0.0) + core.get("kick_ahead", 0.0)
        return view.at[:, 1].add(core.get("aim_punch", 0.0))

    def _shot_line(self, core: State, target: Any) -> Any:
        """A x 2: the yaw and pitch (degrees) each agent's rounds leave by, before the spread: its view and its aim
        error when a motor turns it, else the line to its `target`."""
        line = core["positions"][target] - core.get("shot_from", core["positions"])
        yaw = jnp.degrees(jnp.arctan2(line[:, 1], line[:, 0]))
        pitch = jnp.degrees(jnp.arctan2(line[:, 2], jnp.hypot(line[:, 0], line[:, 1])))
        straight = jnp.stack([yaw, pitch], axis=-1)
        if "view" not in core:
            return straight
        view = self._leaves(core)
        return jnp.where(jnp.isnan(view), straight, view)

    def _off_line(self, core: State, target: Any) -> Any:
        """A x A: how far each agent is off the line of fire of each shooter (its view, else the line to its `target`),
        in degrees past the agent's half width; 180 for one behind the shooter, inf for the shooter itself."""
        way = core["positions"][None, :, :] - core.get("shot_from", core["positions"])[:, None, :]
        yaw, pitch = jnp.radians(self._shot_line(core, target)).T
        level = jnp.cos(pitch)
        line = jnp.stack([level * jnp.cos(yaw), level * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)[:, None]
        along = jnp.sum(way * line, axis=-1)
        # The one root of a whole matrix in the loop: the distance from the line.
        beside = jnp.sqrt(jnp.sum(jnp.cross(way, line) ** 2, axis=-1))
        off = jnp.where(along > 0.0, jnp.degrees(jnp.arctan2(beside - BODY_RADIUS, along)), 180.0)
        return jnp.where(jnp.eye(off.shape[0], dtype=jnp.bool_), jnp.inf, off)

    def _stray(
        self,
        core: State,
        sight: Any,
        key: Any,
        *,
        tables: GunTables,
        squared: Any,
        target: Any,
        nearest: Any,
        d: Any,
        exposure: Any,
    ) -> Any:
        """A x A: whether shooter s's rounds this tick hit enemy j besides its target, in the kill-rate model. They are
        drawn from a key of their own, so the target's draw keeps its bytes."""
        t = tables
        reach = jnp.minimum(d + BODY_RADIUS, t.cutoff)
        closeness = cone_closeness(core["positions"], nearest, reach, t.spread_tan)
        rate = (self._rate * self._shooter)[:, None] * target[None, :] / (1 + squared / self._half[:, None] ** 2)
        chance = stray_chances(t, closeness=closeness, rate=rate, exposure=exposure, enemy=sight)
        count = len(self.weapons)
        draws = jax.random.uniform(jax.random.fold_in(key, 1), (count, count))
        return core["alive"][None, :] & (draws < chance)

    def trace_key(self) -> Hashable:
        return (
            len(self.weapons),
            self._guns is not None,
            self._sprays,
            self.ammo_noise,
            self.aimed_zoom,
            self.suppression,
            self.team_kill_credit,
            *(() if self.health_noise is None else (self.health_noise,)),
            *(("drops",) if self.drops else ()),
            *(("armour_rounds",) if self.armour_rounds is not None else ()),
            *(("aim_punch",) if self._punched is not None else ()),
            *(() if self.secondaries is None else (self._secondary_rows,)),
            *(() if self.kit_table is None else ("kits",)),
            *(() if self._bullets is None else ("bullets", *self._bullets.trace_key())),
            # Only a batch with teammates looks for one in the line of fire.
            getattr(self, "_has_mates", None),
        )

    def inner_owners(self) -> tuple[object, ...]:
        """The bullets, whose tables (damage, range, pierce, suppression) are inputs of the loop."""
        return () if self._bullets is None else self._bullets.inner_owners()
