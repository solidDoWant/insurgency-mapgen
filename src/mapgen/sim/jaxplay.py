"""Rounds of the simulator's commands on the JAX core: the shared set-up and the probes they read.

`mapgen sim calibrate`, `evolve`, the exploit search, `confirm report` and the generator's screen play
their rounds here. `jax.default_backend()` picks the device. The JAX core is the only core.

`play` builds the agents (the first stage's spawns), the policies, the resupply zones (`mapgen.sim.jaxresupply`), the
engagement model with each agent's gun and optic (the kits of the engine baselines, `mapgen.sim.kits`, or with
loadout variety on, sampled class kits, `mapgen.sim.loadout`) and the checkpoint rules,
adds the probes and plays the batch. A probe is a JAX hook that runs after the rules and keeps what a command measures
in its own state: `SampleLog`
(positions and alive flags sampled like the engine's logs), `KillLog` (where each kill happened), `RouteWatch`
(which route the first attacker to reach the objective took) and `DefenderTally` (the defenders' alive ticks and
those near the active objective). The sanity flags (`mapgen.sim.sanity`) are always computed, by the last hook;
`Played.flags()` reads them.

Sight is the map's ray matrix. The matrix is built once from the mesh when the map has none.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.aimed_zoom import DEFAULT_FOV, magnifies, zoom_factor
from mapgen.sim.armour import HIT_GROUPS, group_factor
from mapgen.sim.constants import TICK
from mapgen.sim.engagement import DEFAULT_PARAMS as ENGAGEMENT_DEFAULTS
from mapgen.sim.guns import stock_spreads
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies, run_together
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.kits import attacker_weapons, defender_weapons, kit_guns, missing_racks
from mapgen.sim.level0hook import Level0Hook, latency_steps
from mapgen.sim.level0order import ORDER_LATENCY
from mapgen.sim.loadout import Loadout, fixed, played_classes, sample
from mapgen.sim.map import SimMap
from mapgen.sim.sanity import DEFAULT_SANITY, JaxSanity, RoundFlags, SanitySettings
from mapgen.sim.settings import DEFAULT_KNOBS, EngagementParams
from mapgen.sim.spawnplaces import spawning

State = dict[str, Any]

# The simulator's team numbers: the attackers and the defenders.
ATTACK: Final = 2
DEFEND: Final = 3
# Kills one round can log; a round has far fewer.
MAX_KILLS: Final = 256

_ray_maps: dict[int, tuple[SimMap, SimMap]] = {}


class JaxPlayError(ValueError):
    """The map cannot be played (no spawn zones)."""


def ray_map(sim: SimMap, mesh: CollisionMesh | None) -> SimMap:
    """The map with a ray matrix: its own, or one cast on `mesh` (kept for the next call with the same map)."""
    if sim.ray_visibility is not None:
        return sim
    if mesh is None:
        raise JaxPlayError(f"simulator map {sim.map_name!r} has no ray matrix and no collision mesh")
    held = _ray_maps.get(id(sim))
    if held is None or held[0] is not sim:
        held = (sim, sim.with_ray_visibility(mesh))
        _ray_maps[id(sim)] = held
    return held[1]


def spawn_agents(sim: SimMap, attackers: int, defenders: int) -> list[AgentSpec]:
    """Attackers and defenders at the spawn points of the first stage's zones."""
    stage = sim.stages[0]
    if stage.attacker_spawn is None or stage.defender_spawn is None:
        raise JaxPlayError("the first stage has no spawn zones")
    attack = spawning(sim, stage.attacker_spawn, ATTACK, attackers)
    return attack + spawning(sim, stage.defender_spawn, DEFEND, defenders)


@dataclass
class Played:
    """A played batch: the batch, its rules and policies, and the probes in the order they were given."""

    batch: JaxBatch
    rules: JaxCheckpointRules
    policies: JaxPolicies
    probes: tuple[Any, ...]
    sanity: JaxSanity

    @property
    def rounds(self) -> list[dict[str, Any]]:
        """The rules' result of each round (`outcome`, `ended_at`, `stages_done`, ...)."""
        out = self.rules.document(self.batch)["rounds"]
        assert isinstance(out, list)
        return out

    def stages_done(self, r: int) -> list[float]:
        """Game seconds each stage of round `r` was taken, those taken only."""
        return [float(t) for t in self.rounds[r]["stages_done"] if t is not None]

    def ended(self, r: int) -> float:
        ended = self.rounds[r]["ended_at"]
        return float(ended) if ended is not None else self.batch.time_limit

    def team_state(self, team: int) -> Any:
        """The final policy state of a team's players, with the rounds first in each leaf."""
        own = self.batch.hook_state[0]
        tree = self.policies._tree[team]
        return jax.tree_util.tree_unflatten(tree, [own[f"state.{team}.{k}"] for k in range(tree.num_leaves)])

    def own(self, probe: Any) -> State:
        return self.batch.hook_state[self.batch.hooks.index(probe)]

    def flags(self) -> RoundFlags:
        """The sanity flags of the played rounds, in round order."""
        return RoundFlags.of(self.own(self.sanity))


def sampled_loadouts(attackers: int, defenders: int, seed: int) -> list[Loadout]:
    """The class kits of a played batch with loadout variety on: the attackers' from the security classes and
    the defenders' from the insurgent ones, each class drawn uniformly among the team's classes whose primary
    can be played (`mapgen.sim.loadout.played_classes`). The kits come from `seed` alone, so every round of
    the seed, in a batch of any size, plays the same kits."""
    round_seed = np.random.SeedSequence(seed)
    return [
        *sample(round_seed, "security", attackers, classes=played_classes("security")),
        *sample(round_seed, "insurgents", defenders, classes=played_classes("insurgents")),
    ]


def play(
    sim: SimMap,
    policies: Any,
    *,
    attackers: int,
    defenders: int,
    seed: int,
    rounds: int,
    first_round: int = 0,
    time_limit: float | None = None,
    engagement: EngagementParams = ENGAGEMENT_DEFAULTS,
    probes: Sequence[Any] = (),
    sanity: SanitySettings = DEFAULT_SANITY,
    reactions: Mapping[int, float] | None = None,
    rate_scales: Mapping[int, float] | None = None,
    loadout_variety: bool = False,
    loadouts: Sequence[Loadout] | None = None,
    weapon_spread: bool = False,
    armour: bool = False,
    aimed_zoom: bool = False,
    view_fov: float = DEFAULT_FOV,
) -> Played:
    """Play `rounds` rounds from `first_round` of `seed`. `policies(agents)` builds the policy hook.

    `reactions` (seconds) and `rate_scales` (kill-rate multipliers), by team, give a side its own values in
    the engagement model; a team they leave out keeps the shared reaction time and a multiplier of 1.
    `loadout_variety` and `loadouts` choose each agent's kit; `weapon_spread`, `armour` and `aimed_zoom`
    turn on their features."""
    played = prepare(
        sim,
        policies,
        attackers=attackers,
        defenders=defenders,
        seed=seed,
        rounds=rounds,
        first_round=first_round,
        time_limit=time_limit,
        engagement=engagement,
        probes=probes,
        sanity=sanity,
        reactions=reactions,
        rate_scales=rate_scales,
        loadout_variety=loadout_variety,
        loadouts=loadouts,
        weapon_spread=weapon_spread,
        armour=armour,
        aimed_zoom=aimed_zoom,
        view_fov=view_fov,
    )
    played.batch.run()
    return played


def play_together(prepared: Sequence[Played]) -> list[Played]:
    """Play batches built by `prepare` that differ only in parameter values (a policy's params, the
    engagement's numbers) as one batched loop (`run_together`). Each comes out as `play` would give it."""
    run_together([p.batch for p in prepared])
    return list(prepared)


def prepare(
    sim: SimMap,
    policies: Any,
    *,
    attackers: int,
    defenders: int,
    seed: int,
    rounds: int,
    first_round: int = 0,
    time_limit: float | None = None,
    engagement: EngagementParams = ENGAGEMENT_DEFAULTS,
    probes: Sequence[Any] = (),
    sanity: SanitySettings = DEFAULT_SANITY,
    reactions: Mapping[int, float] | None = None,
    rate_scales: Mapping[int, float] | None = None,
    bucket: Callable[[int], int] | None = None,
    loadout_variety: bool = False,
    loadouts: Sequence[Loadout] | None = None,
    weapon_spread: bool = False,
    armour: bool = False,
    aimed_zoom: bool = False,
    view_fov: float = DEFAULT_FOV,
) -> Played:
    """The batch `play` plays, with its hooks and probes set up and not yet played; the arguments are `play`'s.
    `bucket` pads the map's axes and tables to bucket lengths (`JaxBatch`), so maps of other sizes can share a loop.

    Each agent's kit: `loadouts` (attackers first) when given; with `loadout_variety` on, the class kits that
    `sampled_loadouts` draws for `seed`; otherwise the fixed kits of the engine baselines. The engagement model
    takes each agent's weapon and optic from its kit, and the agent observes the kit.

    Every bot moves through the motor under the scripted level 0 (`mapgen.sim.level0hook.Level0Hook`), as in the
    environments of levels 1 and 2, and holds level 0's gun: it waits its measured rack time after a respawn or a
    resupply (that of the first spawn runs in the freeze before the round), and reloads only on an order. A weapon
    with no measured rack time plays with its class stand-in's (`mapgen.sim.kits.rack_stand_ins`); a weapon with
    neither refuses the run (`JaxPlayError`, naming the weapons).

    `weapon_spread` (off by default) gives the measured weapons their spread cone and pellets
    (`mapgen.sim.guns.stock_spreads`): the played rounds stand for recordings of the stock
    theater.

    `armour` (off by default) scales the kill rate of the shots at each agent by the damage factor of the armour
    in its kit for the hit group the shooter aims at (`mapgen.sim.armour.group_factor`).

    A magnified optic in an agent's kit lengthens that agent's half distance by the zoom of its scope FOV
    (`mapgen.sim.aimed_zoom`), for a player whose FOV setting is `view_fov` degrees. Other optics and iron sights get
    no zoom unless `aimed_zoom` (off by default) is on: then each agent's half distance is also lengthened by the zoom
    of its weapon's own sights."""
    if loadouts is None and loadout_variety:
        loadouts = sampled_loadouts(attackers, defenders, seed)
    if loadouts is None:
        weapons = attacker_weapons(attackers) + defender_weapons(defenders)
        views = [fixed(w) for w in weapons]
    else:
        if len(loadouts) != attackers + defenders:
            raise JaxPlayError("the played round needs one loadout for each agent")
        weapons = [kit.primary for kit in loadouts]
        views = [kit.view() for kit in loadouts]
    if missing := missing_racks(weapons):
        raise JaxPlayError(f"these weapons have no measured rack time: {', '.join(missing)}")
    agents = [
        replace(spec, loadout=view) for spec, view in zip(spawn_agents(sim, attackers, defenders), views, strict=True)
    ]
    hook = policies(len(agents))
    scoped = [magnifies(view.optic) for view in views]
    zoom = [
        zoom_factor(weapon, view_fov, optic=view.optic) if aimed_zoom or magnified else 1.0
        for weapon, view, magnified in zip(weapons, views, scoped, strict=True)
    ]
    teams = [spec.team for spec in agents]
    rules = JaxCheckpointRules(sim)
    engage = JaxEngagement(
        ["rifle"] * len(agents),
        engagement,
        reactions=None if reactions is None else [reactions.get(t, engagement.reaction_time) for t in teams],
        rate_scales=None if rate_scales is None else [rate_scales.get(t, 1.0) for t in teams],
        guns=kit_guns(weapons, stock_spreads(weapon_spread)),
        optics=[view.optic for view in views],
        armour_rounds=np.broadcast_to(
            np.asarray([[group_factor(view.armour, g) for g in HIT_GROUPS] for view in views], np.float32),
            (rounds, len(views), len(HIT_GROUPS)),
        )
        if armour
        else None,
        # None when no agent has a zoom, so that those rounds keep the step function without the factors.
        aimed_zoom=zoom if aimed_zoom or any(scoped) else None,
        waited=rules.settings.preround_time,
    )
    knobs = [
        DEFAULT_KNOBS if reactions is None or t not in reactions else replace(DEFAULT_KNOBS, reaction_time=reactions[t])
        for t in teams
    ]
    motor = Level0Hook(
        hook,
        ATTACK,
        None,
        (),
        scripted_teams=sorted(set(teams)),
        latency=latency_steps(ORDER_LATENCY, TICK),
        knobs=knobs,
    )
    watch = JaxSanity(sanity)
    batch = JaxBatch(
        sim,
        agents,
        seed=seed,
        rounds=rounds,
        first_round=first_round,
        time_limit=rules.time_limit if time_limit is None else time_limit,
        hooks=(motor, JaxResupply(who=[t == ATTACK for t in teams]), engage, rules, *probes, watch),
        ends_on_arrival=False,
        bucket=bucket,
    )
    return Played(batch, rules, hook, tuple(probes), watch)


class SampleLog:
    """Positions and alive flags of every agent, and the active stage, sampled every `period` seconds while
    the round runs."""

    def __init__(self, period: float) -> None:
        self.every = round(period / TICK)

    def trace_key(self) -> Hashable:
        return self.every

    def setup(self, batch: JaxBatch) -> State:
        rounds, agents = batch.alive.shape
        count = batch.limit_ticks // self.every + 1
        return {
            "xy": np.zeros((rounds, count, agents, 2), np.float32),
            "alive": np.zeros((rounds, count, agents), bool),
            "live": np.zeros((rounds, count), bool),
            "stage": np.zeros((rounds, count), np.int32),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        index = tick // self.every
        due = (tick % self.every == 0) & ~core["round_over"]
        xy = jnp.where(due, core["positions"][:, :2], own["xy"][index])
        alive = jnp.where(due, core["alive"], own["alive"][index])
        return core, {
            "xy": own["xy"].at[index].set(xy),
            "alive": own["alive"].at[index].set(alive),
            "live": own["live"].at[index].set(due | own["live"][index]),
            "stage": own["stage"].at[index].set(jnp.where(due, core["stage"], own["stage"][index])),
        }


class KillLog:
    """The position, the agent index and the tick of every victim, in the order the deaths happened."""

    def trace_key(self) -> Hashable:
        return MAX_KILLS

    def setup(self, batch: JaxBatch) -> State:
        rounds, agents = batch.alive.shape
        return {
            "was_alive": np.ones((rounds, agents), bool),
            "respawns": np.zeros((rounds, agents), np.int32),
            "last_xy": np.asarray(batch.positions)[:, :, :2].astype(np.float32),
            "count": np.zeros(rounds, np.int32),
            "xy": np.zeros((rounds, MAX_KILLS, 2), np.float32),
            "victim": np.full((rounds, MAX_KILLS), -1, np.int32),
            "tick": np.zeros((rounds, MAX_KILLS), np.int32),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        # The rules hook runs before the probes and a respawn can put a victim back on its feet in the
        # tick it died, so a rise in the respawn count is a death too.
        died = own["was_alive"] & (~core["alive"] | (core["respawns"] > own["respawns"]))
        slot = own["count"] + jnp.cumsum(died) - 1
        slot = jnp.where(died & (slot < MAX_KILLS), slot, MAX_KILLS)
        # A respawn moves the victim to the respawn point, so a victim whose respawn count rose is logged where it
        # stood at the end of the last tick.
        revived = core["respawns"] > own["respawns"]
        where = jnp.where(revived[:, None], own["last_xy"], core["positions"][:, :2])
        xy = own["xy"].at[slot].set(where, mode="drop")
        victim = own["victim"].at[slot].set(jnp.arange(died.shape[0], dtype=jnp.int32), mode="drop")
        when = own["tick"].at[slot].set(jnp.full(died.shape[0], tick, jnp.int32), mode="drop")
        return core, {
            "was_alive": core["alive"],
            "respawns": core["respawns"],
            "last_xy": core["positions"][:, :2],
            "count": own["count"] + died.sum(),
            "xy": xy,
            "victim": victim,
            "tick": when,
        }


def kills_of(own: State, r: int) -> list[tuple[float, float]]:
    count = min(int(own["count"][r]), MAX_KILLS)
    return [(float(x), float(y)) for x, y in own["xy"][r][:count]]


class RouteWatch:
    """The route (an index into `routes`) the first attacker to reach the objective last walked.

    A route is a list of nav area ids; an area on exactly one route belongs to it. `arrival` is -2 until an
    attacker (one of the first `side` agents) stands in the first stage's objective, then the route that
    attacker walked last, or -1 when none."""

    def __init__(self, sim: SimMap, routes: Sequence[Sequence[int]], side: int) -> None:
        stage = sim.stages[0]
        self.objective = frozenset(stage.objective.nav_areas) if stage.objective is not None else frozenset()
        counts: dict[int, int] = {}
        for route in routes:
            for area in set(route):
                counts[area] = counts.get(area, 0) + 1
        self.exclusive = {a: k for k, route in enumerate(routes) for a in route if counts[a] == 1}
        self.side = side

    def trace_key(self) -> Hashable:
        return self.side

    def setup(self, batch: JaxBatch) -> State:
        ids = batch.geometry.ids
        self._route_of = jnp.asarray([self.exclusive.get(int(a), -1) for a in ids], jnp.int32)
        self._in_objective = jnp.asarray([int(a) in self.objective for a in ids], bool)
        rounds = batch.alive.shape[0]
        return {
            "last": np.full((rounds, self.side), -1, np.int32),
            "arrival": np.full(rounds, -2, np.int32),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        side = self.side
        alive = core["alive"][:side]
        area = core["area_index"][:side]
        route = self._route_of[area]
        last = jnp.where(alive & (route >= 0), route, own["last"])
        inside = alive & self._in_objective[area]
        first = jnp.argmax(inside)
        arrival = jnp.where((own["arrival"] == -2) & inside.any(), last[first], own["arrival"])
        return core, {"last": last, "arrival": arrival}


class DefenderTally:
    """Per round: the defenders' alive ticks while the round runs, and those within `near` of the active objective."""

    def __init__(self, sim: SimMap, first_defender: int, near: float) -> None:
        none = (np.nan,) * 3
        self.objectives = np.array([st.objective.position if st.objective else none for st in sim.stages] or [none])
        self.first = first_defender
        self.near = near

    def trace_key(self) -> Hashable:
        return (self.first, self.near)

    def setup(self, batch: JaxBatch) -> State:
        rounds = batch.alive.shape[0]
        self._target = jnp.asarray(self.objectives, jnp.float32)
        return {"alive": np.zeros(rounds, np.int32), "near": np.zeros(rounds, np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        target = self._target[core["stage"]]
        live = core["alive"][self.first :] & ~core["round_over"] & ~jnp.isnan(target[0])
        distance = jnp.sqrt(((core["positions"][self.first :] - target) ** 2).sum(axis=1))
        return core, {
            "alive": own["alive"] + live.sum(),
            "near": own["near"] + (live & (distance <= self.near)).sum(),
        }


__all__ = [
    "ATTACK",
    "DEFEND",
    "DefenderTally",
    "JaxPlayError",
    "KillLog",
    "Played",
    "RouteWatch",
    "SampleLog",
    "kills_of",
    "play",
    "ray_map",
    "sampled_loadouts",
    "spawn_agents",
]
