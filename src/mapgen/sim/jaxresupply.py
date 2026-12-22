"""Resupply zones with their delay on the JAX core.

A player standing in its team's resupply zone gets its health and ammunition back, and a pending kit
change applies (`docs/design/game-mechanics.md`, Resupply). The stock maps have no separate resupply
entity: a player in an enabled `ins_spawnzone` of its team resupplies there, and the generator's resupply
points are those zones too (`mapgen.build.speccheck`). So the zone of a team in a stage is its spawn zone in
that stage (`SimStage.attacker_spawn`, `SimStage.defender_spawn`).

`JaxResupply` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before `JaxEngagement` in the hook list.
Each tick it marks who stands in its spawn zone (``in_spawn_zone``) and the live agents that resupply now in the core
state (``resupplied``): an agent in its
zone resupplies when the delay since its last resupply has passed, so it gets one refresh per delay however
long it stays. The engagement's guns read the mark (`mapgen.sim.jaxguns.gun_tick`). When the core state
keeps each agent's ``health``, a resupply sets it to the full health of a spawn (`FULL_HEALTH`).

The delay. The engine computes it from a base, a maximum, a penalty per resupply and grace periods. The
checkpoint cfg sets `mp_player_resupply_coop_delay_base` 15, `mp_player_resupply_coop_delay_max` 15 and
`mp_player_resupply_coop_delay_penalty` 0, so the delay is a flat 15 seconds (`RESUPPLY_DELAY`).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH, TICK

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

# Seconds between two resupplies of one player: the checkpoint cfg's co-op delay base and maximum (both 15)
# with a penalty of 0.
RESUPPLY_DELAY: Final = 15.0


def spawn_zone_table(batch: JaxBatch) -> tuple[Any, Any]:
    """The spawn zones of the batch's map as device arrays: whether an area is in the zone of a team in a stage
    (stages x teams x areas), and each agent's row in the team axis (`in_own_spawn_zone` reads both)."""
    g = batch.geometry
    stages = batch.sim_map.stages
    teams = sorted({int(t) for t in batch.team})
    zone = np.zeros((max(1, len(stages)), len(teams), len(g.ids)), dtype=bool)
    for i, stage in enumerate(stages):
        for spawn in (stage.attacker_spawn, stage.defender_spawn):
            if spawn is None or spawn.team not in teams:
                continue
            for area in spawn.nav_areas:
                if area in g.index:
                    zone[i, teams.index(spawn.team), g.index[area]] = True
    # Padded areas are in no zone.
    side = jnp.asarray([teams.index(int(t)) for t in batch.team], jnp.int32)
    return jnp.asarray(batch.padded(zone, False, (2,))), side


def in_own_spawn_zone(zone: Any, side: Any, core: State) -> Any:
    """Per agent, whether it stands in the spawn zone of its team in the round's stage."""
    return zone[jnp.clip(core["stage"], 0, zone.shape[0] - 1), side, core["area_index"]]


def friendly_factor(team: Any, in_spawn: Any, factors: Any, attacker: Any) -> Any:
    """Per agent, the factor on the damage that agent `attacker` does to it by a bullet, a blast or a fire: 1 for an
    enemy and for the attacker itself. For a teammate it is `factors[0]`, or `factors[1]` when either of the two is in
    its own spawn zone (`in_spawn`, `in_own_spawn_zone`). `team` is each agent's team."""
    mates = (team == team[attacker]) & (jnp.arange(team.shape[0]) != attacker)
    return jnp.where(mates, jnp.where(in_spawn | in_spawn[attacker], factors[1], factors[0]), 1.0)


class JaxResupply:
    """The resupply hook: `delay` seconds between two refreshes of one agent. With `when_missing` an agent asks for
    one only while it misses health or an explosive of its kit, as a player presses the resupply key: a refresh makes
    its gun rack again, so an agent that waits in its zone with a full kit is left alone. It then goes after the
    explosives hook. `who` says for each agent whether it can resupply (default: all)."""

    def __init__(
        self, delay: float = RESUPPLY_DELAY, *, when_missing: bool = False, who: Sequence[bool] | None = None
    ) -> None:
        if not delay > 0:
            raise ValueError(f"the resupply delay must be positive, not {delay}")
        self.delay = delay
        self.when_missing = when_missing
        self.who = who

    def trace_key(self) -> Hashable:
        # The zones, the delay and who resupplies are loop inputs.
        return (self.when_missing,)

    def setup(self, batch: JaxBatch) -> State:
        self._zone, self._side = spawn_zone_table(batch)
        self._delay_ticks = jnp.asarray(max(1, round(self.delay / TICK)), jnp.int32)
        rounds, agents = batch.alive.shape
        self._who = jnp.ones(agents, bool) if self.who is None else jnp.asarray(self.who, bool)
        batch.state["resupplied"] = np.zeros((rounds, agents), dtype=bool)
        batch.state["in_spawn_zone"] = np.zeros((rounds, agents), dtype=bool)
        # Each round reads its own row of the full kits.
        full = {"full": np.array(batch.state["explosive_count"])} if self.when_missing else {}
        return {"next_tick": np.zeros((rounds, agents), dtype=np.int32), **full}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        inside = in_own_spawn_zone(self._zone, self._side, core)
        live = core["alive"] & ~core["round_over"]
        now = live & self._who & inside & (tick >= own["next_tick"])
        if self.when_missing:
            held, full = core["explosive_count"], own["full"]
            if "kit_explosives" in core:
                # A drawn kit: every life has its own.
                full = core["kit_explosives"][:, : held.shape[-1]]
            missing = (held < full).any(axis=-1)
            if "health" in core:
                missing = missing | (core["health"] < FULL_HEALTH)
            now = now & missing
        next_tick = jnp.where(now, tick + self._delay_ticks, own["next_tick"])
        core = {**core, "resupplied": now, "in_spawn_zone": inside}
        if "health" in core:
            core["health"] = jnp.where(now, jnp.asarray(FULL_HEALTH, core["health"].dtype), core["health"])
        return core, {**own, "next_tick": next_tick}


__all__ = ["RESUPPLY_DELAY", "JaxResupply", "friendly_factor", "in_own_spawn_zone", "spawn_zone_table"]
