"""Spawn protection on the JAX core: a Security player cannot be hurt by other players just after it spawns.

The rule, read in the server library:

* The attackers have it (Security in checkpoint), after every spawn. The defenders have none.
* It lasts `GameSettings.spawn_protect_time` seconds from the spawn. The freeze before the round counts, and the
  simulated round starts after it, so at the round start `GameSettings.preround_time` of it is already gone.
* It holds only while the player stands in the spawn zone of its team in the stage that is played now. A player that
  goes back in before the time is over is safe again.
* A bullet that the player fires more than `FIRE_GRACE` seconds after the spawn ends it. A grenade does not.
* It stops all that another player's hit does: the damage, the flames, the slow-down and the view kick. Damage to
  oneself and falls still hurt.

`JaxSpawnProtection` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). It goes last, after the hooks that deal damage and
place players. At the end of each tick it writes ``protected`` (one flag per agent) in the core state for the next tick,
and the hooks that deal damage read it. So a player is safe from the first tick of a life, and one that walks out of its
zone is open to fire at most one tick late.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.jaxresupply import in_own_spawn_zone, spawn_zone_table
from mapgen.sim.settings import GameSettings

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

# A bullet fired this many seconds after the spawn, or sooner, does not end the protection.
FIRE_GRACE: Final = 5.0


class JaxSpawnProtection:
    def __init__(self, settings: GameSettings) -> None:
        self.seconds, self.preround = settings.spawn_protect_time, settings.preround_time

    def trace_key(self) -> Hashable:
        # The zones, the teams and the times are loop inputs.
        return ()

    def setup(self, batch: JaxBatch) -> State:
        self._zone, self._side = spawn_zone_table(batch)
        self._has_it = jnp.asarray(np.asarray(batch.team) == batch.sim_map.attacking_team)
        self._ticks = jnp.asarray(round(self.seconds / TICK), jnp.int32)
        self._grace = jnp.asarray(round(FIRE_GRACE / TICK), jnp.int32)
        state = batch.state
        rounds, agents = batch.alive.shape
        spawned = np.full((rounds, agents), -round(self.preround / TICK), dtype=np.int32)
        ended = np.zeros((rounds, agents), dtype=bool)
        # The batch places its agents after the setup, so the first areas come from the starts of their paths.
        index = batch.geometry.index
        starts = jnp.asarray([[index[path[0]] for path in row] for row in batch.paths], jnp.int32)
        placed = {"stage": jnp.asarray(state["stage"]), "area_index": starts}
        inside = jax.vmap(lambda core: in_own_spawn_zone(self._zone, self._side, core))(placed)
        state["protected"] = np.asarray(self._holds(inside, jnp.asarray(state["alive"]), spawned, ended, 0))
        return {"spawn_tick": spawned, "ended": ended, "respawns": np.asarray(state["respawns"]).copy()}

    def _holds(self, inside: Any, alive: Any, spawned: Any, ended: Any, tick: Any) -> Any:
        """Which agents nobody else can hurt in `tick`."""
        return self._has_it & inside & alive & ~ended & (tick - spawned < self._ticks)

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        came_back = core["respawns"] != own["respawns"]
        spawned = jnp.where(came_back, tick + 1, own["spawn_tick"])
        fired_late = (core["shots_fired"] > 0) & (tick - spawned > self._grace)
        ended = ~came_back & (own["ended"] | fired_late)
        inside = in_own_spawn_zone(self._zone, self._side, core)
        core = {**core, "protected": self._holds(inside, core["alive"], spawned, ended, tick + 1)}
        return core, {"spawn_tick": spawned, "ended": ended, "respawns": core["respawns"]}


def unshielded(core: State) -> Any:
    """Per agent, whether another player can hurt it; all of them when no hook plays the protection."""
    return ~core["protected"] if "protected" in core else jnp.ones_like(core["alive"])


__all__ = ["FIRE_GRACE", "JaxSpawnProtection", "unshielded"]
