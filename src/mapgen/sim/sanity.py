"""Sanity flags of simulated rounds: stalled, idle, camping and impossible rounds.

The simulator flags its own broken-looking rounds. Four flags are computed for each round, inside
the jitted tick loop from what the core already tracks (no per-tick Python):

* `stall`: no objective progress, no kill, no stage taken and no attacker closer to the active objective
  (by walking distance, a new best for that attacker in the stage) for more than `stall_seconds`, while
  both teams have living agents. The clock stops at the first stage the calibration leaves out
  (`COMPARED_STAGES`): from then on the round measures a gap in the nav, not play;
* `idle`: a living agent stays within `idle_radius` units of the place it stood `idle_seconds` ago
  while it has no sight line to an enemy and no assigned hold; the share of agent-time spent idle
  is reported with it;
* `camping`: attackers inside or next to (one nav edge from) the active objective's zone for more
  than `camp_seconds` while the objective makes no progress and no agent dies there;
* `impossible`: a position that is not a finite number, outside the map, or outside the nav area
  the agent counts as in (a bot the motor moves may stand up to `MOTOR_SLACK` units off its area);
  an area index off the nav graph; a stage that moves by other than 0 or +1
  in a tick, or a stage count that jumps by more than one. The core keeps health only from 0 to
  100 and no ammo, so those two cannot be negative and are not checked.

A run is `suspect` when any flag's share of rounds is above `suspect_share`. The thresholds are
fields of `SanitySettings`; the defaults are the owner's decision.

`SanityTables` and `sanity_tick` are the per-round rule on plain arrays; `JaxSanity` is the hook
that runs it in a `JaxBatch` (put it last, after the checkpoint rules and the policies, which
publish the stage, the objective progress and the agents' holds in the core state).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from mapgen.sim.constants import TICK
from mapgen.sim.hullfield import PAD

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch

State = dict[str, Any]

# The stages compared on a map, when fewer than all. In verticality_coop's shipped nav, the area of the cache of
# its stage 4 (index 4) lies in a group of areas that nothing links into: neither the puppets nor the game's own
# bots can path there, so from that stage on the engine rounds measure the gap in the nav, not play. Both sides of
# its rounds are compared up to the moment that stage starts, and the stall flag stops there too. The reachable
# surfaces of the simulator map are the way to lift this later.
COMPARED_STAGES: Final[dict[str, int]] = {"verticality_coop": 4}

# Stands for "no distance yet" in the state, which must stay finite for the JSON output.
NO_COST: Final = 1e30

FLAGS: Final = ("stall", "idle", "camping", "impossible")
# The most flagged round ids listed for each flag in a summary.
MAX_LISTED_ROUNDS: Final = 20
# Rounds recorded because they are flagged, at most, when the run does not say otherwise.
DEFAULT_RECORD_FLAGGED_MAX: Final = 8
# Positions may sit this far outside a nav area's rectangle (float32 noise, the clip to the rectangle).
_SLACK: Final = 1.0
# The same for a bot the motor moves (`mapgen.sim.level0hook.Level0Hook`). It walks on the floor, which reaches past
# the nav areas and lies between two that do not touch. The hull field ends this far from the areas, so a bot
# farther out has left the world.
MOTOR_SLACK: Final = PAD


@dataclass(frozen=True)
class SanitySettings:
    stall_seconds: float = 60.0
    idle_seconds: float = 30.0
    idle_radius: float = 128.0
    camp_seconds: float = 20.0
    # A run is suspect when more than this share of its rounds carries any one flag.
    suspect_share: float = 0.02


DEFAULT_SANITY: Final = SanitySettings()


def compared_stages(map_name: str, stages: int) -> int:
    """How many of a map's `stages` the calibration compares, and the stall flag counts."""
    return max(1, min(stages, COMPARED_STAGES.get(map_name, stages)))


def _ticks_over(seconds: float) -> int:
    """The tick count that a time must exceed: `seconds` of ticks."""
    return round(seconds / TICK)


class SanityTables(NamedTuple):
    """The map and scenario facts the rule reads, on the device."""

    attackers: Any  # A, bool
    near: Any  # S x N, bool: areas of the stage's zone and the areas one edge away
    has_objective: Any  # S, bool
    rects: Any  # N x 4: min x, min y, max x, max y
    bounds: Any  # 4: the map's bounding rectangle
    cost: Any  # S x N: walking distance from each area to the stage's zone, inf where there is no way
    stall_ticks: int
    idle_ticks: int
    camp_ticks: int
    idle_radius: float
    stall_stages: int  # the stall clock runs while the stage index is below this
    slack: float = _SLACK  # how far a position may sit outside its area and the map


def neighbour_lists(source: Any, target: Any, count: int) -> list[list[int]]:
    """For each of `count` areas the indices of the areas one edge away, from the edge ends."""
    found: list[list[int]] = [[] for _ in range(count)]
    for a, b in zip(source.tolist(), target.tolist(), strict=True):
        found[a].append(b)
        found[b].append(a)
    return found


def zone_costs(zone: np.ndarray[Any, Any], source: Any, target: Any, distance: Any) -> np.ndarray[Any, Any]:
    """For each stage (row of `zone`, S x N bool) the walking distance from every area to the nearest area of its
    zone along the nav edges (`source` to `target`, `distance` long); inf where the zone cannot be reached."""
    stages, count = zone.shape
    cost = np.full((stages, count), np.inf)
    if len(source) == 0:
        cost[zone] = 0.0
        return cost
    # Reversed edges, so that a search from the zone gives the distance to walk to it. Zero lengths stay edges.
    graph = csr_array((np.maximum(np.asarray(distance, np.float64), 1e-6), (target, source)), shape=(count, count))
    for stage in range(stages):
        if zone[stage].any():
            cost[stage] = dijkstra(graph, directed=True, indices=np.flatnonzero(zone[stage]), min_only=True)
    return cost


def sanity_tables(
    *,
    attackers: np.ndarray[Any, Any],
    zone: np.ndarray[Any, Any],
    neighbours: list[list[int]],
    has_objective: np.ndarray[Any, Any],
    rects: np.ndarray[Any, Any],
    settings: SanitySettings,
    cost: np.ndarray[Any, Any] | None = None,
    stall_stages: int | None = None,
    slack: float = _SLACK,
) -> SanityTables:
    """Tables from the stages' zone areas (S x N bool), each area's neighbour indices, and the area rectangles.
    `cost` is `zone_costs` (without it no walking counts as progress) and `stall_stages` the number of stages whose
    time can stall (all by default)."""
    near = zone.copy()
    for stage in range(zone.shape[0]):
        for area in np.flatnonzero(zone[stage]):
            near[stage, neighbours[int(area)]] = True
    bounds = np.array([rects[:, 0].min(), rects[:, 1].min(), rects[:, 2].max(), rects[:, 3].max()])
    f = jnp.float32
    return SanityTables(
        jnp.asarray(attackers),
        jnp.asarray(near),
        jnp.asarray(has_objective),
        jnp.asarray(rects, f),
        jnp.asarray(bounds, f),
        jnp.asarray(np.full(zone.shape, np.inf) if cost is None else cost, f),
        _ticks_over(settings.stall_seconds),
        _ticks_over(settings.idle_seconds),
        _ticks_over(settings.camp_seconds),
        settings.idle_radius,
        zone.shape[0] if stall_stages is None else stall_stages,
        slack,
    )


def sanity_init(count: int) -> State:
    """The state of one round, as NumPy arrays."""
    return {
        "last_event": np.zeros((), np.int32),
        "prev_alive": np.ones(count, bool),
        "prev_progress": np.zeros((), np.float32),
        "prev_stage": np.zeros((), np.int32),
        "prev_done": np.zeros((), np.int32),
        "best_cost": np.full(count, NO_COST, np.float32),
        "anchor": np.full((count, 2), np.nan, np.float32),
        "idle_run": np.zeros(count, np.int32),
        "camp_run": np.zeros((), np.int32),
        "flags": np.zeros(len(FLAGS), bool),
        "idle_agent_ticks": np.zeros((), np.int32),
        "agent_ticks": np.zeros((), np.int32),
        "friendly_kills": np.zeros((), np.int32),
    }


def sanity_tick(
    t: SanityTables,
    own: State,
    *,
    tick: Any,
    live: Any,
    alive: Any,
    position: Any,
    area: Any,
    seeing: Any,
    holding: Any,
    stage: Any,
    progress: Any,
    stages_done: Any,
) -> State:
    """One tick of one round. `live` is whether the round is still being played; `position` is A x 3,
    `area` the area index of each agent, `seeing` whether it has a sight line to an enemy, `holding`
    whether its policy ordered it to stay where it is, `progress` the active objective's progress."""
    tick = jnp.asarray(tick, jnp.int32)
    stage = jnp.asarray(stage, jnp.int32)
    stages_done = jnp.asarray(stages_done, jnp.int32)
    flags = own["flags"]

    kills = (own["prev_alive"] & ~alive).any()
    advanced = (stage != own["prev_stage"]) | (stages_done > own["prev_done"])
    moved_on = (progress > own["prev_progress"] + 1e-9) | advanced
    # An attacker that gets closer to the objective than it has been in this stage is making progress.
    here = t.cost[jnp.clip(stage, 0, t.cost.shape[0] - 1), jnp.clip(area, 0, t.cost.shape[1] - 1)]
    best = jnp.where(advanced | ~alive, NO_COST, own["best_cost"])
    closer = alive & t.attackers & (here < best - 1.0)
    best = jnp.where(closer, here, best)
    both = (alive & t.attackers).any() & (alive & ~t.attackers).any()
    last_event = jnp.where(kills | moved_on | closer.any() | ~both, tick, own["last_event"])
    stall = live & (stage < t.stall_stages) & (tick - last_event > t.stall_ticks)

    xy = position[:, :2]
    free = ~jnp.isfinite(xy).all(axis=1) | ~alive
    gap = jnp.sqrt(((xy - own["anchor"]) ** 2).sum(axis=1))
    stayed = gap <= t.idle_radius  # NaN (the first tick) is not "stayed"
    # With a team dead no agent has an enemy to see, so standing about is not a fault of the agent.
    still = alive & stayed & ~seeing & ~holding & ~free & both
    idle_run = jnp.where(still, own["idle_run"] + 1, 0)
    anchor = jnp.where(still[:, None], own["anchor"], xy)
    idle_now = live & (idle_run > t.idle_ticks)
    idle = idle_now.any()

    nearby = t.near[stage][jnp.clip(area, 0, t.near.shape[1] - 1)] & alive & t.attackers
    # A kill in or next to the zone is a fight, not camping.
    fought = (own["prev_alive"] & ~alive & t.near[stage][jnp.clip(area, 0, t.near.shape[1] - 1)]).any()
    waiting = live & nearby.any() & t.has_objective[stage] & ~moved_on & ~fought
    camp_run = jnp.where(waiting, own["camp_run"] + 1, 0)
    camping = camp_run > t.camp_ticks

    safe = jnp.clip(area, 0, t.rects.shape[0] - 1)
    rect = t.rects[safe]
    outside_area = (xy < rect[:, :2] - t.slack).any(axis=1) | (xy > rect[:, 2:] + t.slack).any(axis=1)
    outside_map = (xy < t.bounds[:2] - t.slack).any(axis=1) | (xy > t.bounds[2:] + t.slack).any(axis=1)
    off_graph = (area < 0) | (area >= t.rects.shape[0])
    bad_position = ~jnp.isfinite(position).all(axis=1) | outside_area | outside_map | off_graph
    jumped = (stage - own["prev_stage"] < 0) | (stage - own["prev_stage"] > 1) | (stages_done - own["prev_done"] > 1)
    impossible = live & (bad_position.any() | jumped)

    now = jnp.stack([stall, idle, camping, impossible])
    return {
        "last_event": last_event,
        "prev_alive": alive,
        "prev_progress": jnp.where(live, jnp.asarray(progress, jnp.float32), own["prev_progress"]),
        "prev_stage": stage,
        "prev_done": stages_done,
        "best_cost": best.astype(jnp.float32),
        "anchor": anchor.astype(jnp.float32),
        "idle_run": idle_run.astype(jnp.int32),
        "camp_run": camp_run.astype(jnp.int32),
        "flags": flags | now,
        "idle_agent_ticks": own["idle_agent_ticks"] + idle_now.sum().astype(jnp.int32),
        "agent_ticks": own["agent_ticks"] + (live & alive).sum().astype(jnp.int32),
        "friendly_kills": own["friendly_kills"],
    }


class JaxSanity:
    """The sanity flags as a JAX hook. Put it last in the hook list; create one for each batch.

    After the run, `result(batch)` reads the flags. The hook reads `stage`, `objective_progress`,
    `stages_done` and `holding` from the core state, which the checkpoint rules and the policies publish."""

    def __init__(self, settings: SanitySettings = DEFAULT_SANITY) -> None:
        self.settings = settings

    def setup(self, batch: JaxBatch) -> State:
        g = batch.geometry
        n = len(g.ids)
        stages = batch.sim_map.stages
        zone = np.zeros((max(len(stages), 1), n), dtype=bool)
        for i, stage in enumerate(stages):
            for area in stage.objective_areas:
                zone[i, g.index[area]] = True
        tables = sanity_tables(
            attackers=batch.team == batch.sim_map.attacking_team,
            zone=zone,
            neighbours=neighbour_lists(g.source, g.target, n),
            has_objective=np.array([st.objective is not None for st in stages] or [False]),
            rects=np.asarray(g.rects),
            settings=self.settings,
            cost=zone_costs(zone, g.source, g.target, g.distance),
            stall_stages=compared_stages(batch.sim_map.map_name, len(stages)),
            slack=MOTOR_SLACK if "motor_driven" in batch.state else _SLACK,
        )
        # Only the arrays are device inputs of the compiled loop; the tick counts are part of `trace_key`.
        self.arrays = (tables.attackers, tables.near, tables.has_objective, tables.rects, tables.bounds, tables.cost)
        self.stall_stages, self.slack = tables.stall_stages, tables.slack
        rounds, count = batch.alive.shape
        one = sanity_init(count)
        return {k: np.broadcast_to(v, (rounds, *v.shape)).copy() for k, v in one.items()}

    def trace_key(self) -> Hashable:
        s = self.settings
        return (
            _ticks_over(s.stall_seconds),
            _ticks_over(s.idle_seconds),
            _ticks_over(s.camp_seconds),
            s.idle_radius,
            self.stall_stages,
            self.slack,
        )

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        s = self.settings
        tables = SanityTables(
            *self.arrays,
            _ticks_over(s.stall_seconds),
            _ticks_over(s.idle_seconds),
            _ticks_over(s.camp_seconds),
            s.idle_radius,
            self.stall_stages,
            self.slack,
        )
        new = sanity_tick(
            tables,
            own,
            tick=tick,
            live=~core["round_over"],
            alive=core["alive"],
            position=core["positions"],
            area=core["area_index"],
            seeing=sight.any(axis=1),
            holding=core["holding"],
            stage=core["stage"],
            progress=core["objective_progress"],
            stages_done=core["stages_done"],
        )
        return core, {**new, "friendly_kills": core["friendly_kills"]}


@dataclass(frozen=True)
class RoundFlags:
    """What the sanity rule found in R rounds."""

    flags: np.ndarray[Any, np.dtype[np.bool_]]  # R x len(FLAGS)
    idle_agent_ticks: np.ndarray[Any, np.dtype[np.int64]]  # R
    agent_ticks: np.ndarray[Any, np.dtype[np.int64]]  # R
    # The agents each round's gunfire killed on their own team; None reads as none.
    friendly_kills: np.ndarray[Any, np.dtype[np.int64]] | None = None

    @classmethod
    def of(cls, own: State) -> RoundFlags:
        return cls(
            np.asarray(own["flags"], dtype=bool),
            np.asarray(own["idle_agent_ticks"], dtype=np.int64),
            np.asarray(own["agent_ticks"], dtype=np.int64),
            np.asarray(own["friendly_kills"], dtype=np.int64),
        )

    @classmethod
    def join(cls, parts: list[RoundFlags]) -> RoundFlags:
        return cls(
            np.concatenate([p.flags for p in parts]),
            np.concatenate([p.idle_agent_ticks for p in parts]),
            np.concatenate([p.agent_ticks for p in parts]),
            np.concatenate([p.friendly for p in parts]),
        )

    @property
    def friendly(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """The friendly kills of each round, zeros when they were not counted."""
        if self.friendly_kills is None:
            return np.zeros(self.flags.shape[0], dtype=np.int64)
        return self.friendly_kills

    def flagged(self) -> np.ndarray[Any, np.dtype[np.int64]]:
        """The indices of the rounds with any flag, sorted."""
        return np.flatnonzero(self.flags.any(axis=1)).astype(np.int64)


def flags_block(found: RoundFlags, settings: SanitySettings = DEFAULT_SANITY) -> dict[str, Any]:
    """The summary block: for each flag the round count, the share of rounds and the first flagged round
    ids (at most `MAX_LISTED_ROUNDS`, sorted), the idle share of agent-time and `suspect`. It also counts
    the gunfire friendly kills (`friendly_kills`: the rounds with any, their ids and the kills); friendly
    fire is normal play, so it never makes a run suspect."""
    rounds = found.flags.shape[0]
    per_flag: dict[str, Any] = {}
    for column, name in enumerate(FLAGS):
        hit = np.flatnonzero(found.flags[:, column])
        per_flag[name] = {
            "rounds": int(hit.size),
            "share": hit.size / rounds if rounds else 0.0,
            "round_ids": [int(i) for i in hit[:MAX_LISTED_ROUNDS]],
        }
    total = int(found.agent_ticks.sum())
    friendly = found.friendly
    with_friendly = np.flatnonzero(friendly > 0)
    return {
        **per_flag,
        "friendly_kills": {
            "rounds": int(with_friendly.size),
            "round_ids": [int(i) for i in with_friendly[:MAX_LISTED_ROUNDS]],
            "kills": int(friendly.sum()),
        },
        "idle_share": int(found.idle_agent_ticks.sum()) / total if total else 0.0,
        "suspect_share": settings.suspect_share,
        "suspect": any(v["share"] > settings.suspect_share for v in per_flag.values()),
    }


def flag_names(row: np.ndarray[Any, Any]) -> list[str]:
    """The names of the flags set in one round's row."""
    return [name for name, on in zip(FLAGS, row.tolist(), strict=True) if on]
