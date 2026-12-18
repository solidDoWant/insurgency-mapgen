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

from mapgen.sim.constants import TICK
from mapgen.sim.limits import SHARE_DELAY

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

NEVER = -1  # the tick of a pair that was never in sight


class JaxSightMemory:
    """The last sighting of each (looker, seen) pair: `last_position` (A x A x 3) and `last_tick` (A x A).

    It also keeps the newest sighting that is at least `SHARE_DELAY` old, `arrived_position` and `arrived_tick`:
    what the looker's teammates know of it. A newer sighting that is still inside the delay does not replace it.
    A ring of the last `delay` ticks of memory delivers each sighting after the delay."""

    def __init__(self, delay_ticks: int | None = None, *, publish_view: bool = False) -> None:
        self.delay = max(1, round(SHARE_DELAY / TICK)) if delay_ticks is None else delay_ticks
        self.publish_view = publish_view

    def trace_key(self) -> Hashable:
        return (self.delay, self.publish_view)

    def setup(self, batch: JaxBatch) -> State:
        rounds, count = batch.alive.shape
        ticks = np.full((rounds, count, count), NEVER, np.int32)
        where = np.zeros((rounds, count, count, 3), np.float32)
        return {
            "last_position": where,
            "last_tick": ticks,
            "arrived_position": where.copy(),
            "arrived_tick": ticks.copy(),
            "ring_position": np.zeros((rounds, self.delay, count, count, 3), np.float32),
            "ring_tick": np.full((rounds, self.delay, count, count), NEVER, np.int32),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, key
        slot = tick % self.delay
        # The slot holds the memory as it was `delay` ticks ago: it has arrived now.
        old_tick, old_position = own["ring_tick"][slot], own["ring_position"][slot]
        newer = old_tick > own["arrived_tick"]
        arrived_tick = jnp.where(newer, old_tick, own["arrived_tick"])
        arrived_position = jnp.where(newer[..., None], old_position, own["arrived_position"])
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
        return core, {
            "last_position": position.astype(jnp.float32),
            "last_tick": last,
            "arrived_position": arrived_position.astype(jnp.float32),
            "arrived_tick": arrived_tick.astype(jnp.int32),
            "ring_position": own["ring_position"].at[slot].set(position.astype(jnp.float32)),
            "ring_tick": own["ring_tick"].at[slot].set(last),
        }
