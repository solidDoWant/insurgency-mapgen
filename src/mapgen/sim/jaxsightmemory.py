"""What each agent last saw of each other agent, as a JAX hook (`mapgen.sim.jaxbatch.JaxHook`).

For every pair (looker, seen) the hook keeps the position the looker last saw the other agent at and the tick
it saw it. It reads only the sight the batch already computed, so it holds nothing a player could not know:
an agent that was never seen has no entry. The level-1 observation reads these to give each bot where the
enemies were last seen and how long ago.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

NEVER = -1  # the tick of a pair that was never in sight


class JaxSightMemory:
    """The last sighting of each (looker, seen) pair: `last_position` (A x A x 3) and `last_tick` (A x A)."""

    def __init__(self, *, publish_view: bool = False) -> None:
        self.publish_view = publish_view

    def trace_key(self) -> Hashable:
        return self.publish_view

    def setup(self, batch: JaxBatch) -> State:
        rounds, count = batch.alive.shape
        if self.publish_view:
            batch.state["view_memory_point"] = np.zeros((rounds, count, 3), np.float32)
            batch.state["view_memory_tick"] = np.full((rounds, count), NEVER, np.int32)
        return {
            "last_position": np.zeros((rounds, count, count, 3), np.float32),
            "last_tick": np.full((rounds, count, count), NEVER, np.int32),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, key
        seen = sight & core["alive"][None, :]
        position = jnp.where(seen[..., None], core["positions"][None, :, :], own["last_position"])
        last = jnp.where(seen, tick, own["last_tick"]).astype(jnp.int32)
        if self.publish_view:
            # The newest own sighting of each looker, for the view that turns toward where an enemy was seen.
            newest = jnp.argmax(last, axis=1)
            rows = jnp.arange(last.shape[0])
            core = {
                **core,
                "view_memory_point": position[rows, newest].astype(jnp.float32),
                "view_memory_tick": last[rows, newest].astype(jnp.int32),
            }
        return core, {"last_position": position.astype(jnp.float32), "last_tick": last}
