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

from collections.abc import Hashable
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


class JaxResupply:
    """The resupply hook: `delay` seconds between two refreshes of one agent."""

    def __init__(self, delay: float = RESUPPLY_DELAY) -> None:
        if not delay > 0:
            raise ValueError(f"the resupply delay must be positive, not {delay}")
        self.delay = delay

    def trace_key(self) -> Hashable:
        # The zones and the delay are loop inputs.
        return ()

    def setup(self, batch: JaxBatch) -> State:
        self._zone, self._side = spawn_zone_table(batch)
        self._delay_ticks = jnp.asarray(max(1, round(self.delay / TICK)), jnp.int32)
        rounds, agents = batch.alive.shape
        batch.state["resupplied"] = np.zeros((rounds, agents), dtype=bool)
        batch.state["in_spawn_zone"] = np.zeros((rounds, agents), dtype=bool)
        return {"next_tick": np.zeros((rounds, agents), dtype=np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        inside = in_own_spawn_zone(self._zone, self._side, core)
        live = core["alive"] & ~core["round_over"]
        now = live & inside & (tick >= own["next_tick"])
        next_tick = jnp.where(now, tick + self._delay_ticks, own["next_tick"])
        core = {**core, "resupplied": now, "in_spawn_zone": inside}
        if "health" in core:
            core["health"] = jnp.where(now, jnp.asarray(FULL_HEALTH, core["health"].dtype), core["health"])
        return core, {"next_tick": next_tick}


__all__ = ["RESUPPLY_DELAY", "JaxResupply", "in_own_spawn_zone", "spawn_zone_table"]
