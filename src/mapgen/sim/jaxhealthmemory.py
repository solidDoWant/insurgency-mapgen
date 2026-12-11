"""When each agent's health last changed, as a JAX hook (`mapgen.sim.jaxbatch.JaxHook`).

A player reads its health off the HUD, and how well it still knows the value depends on how long ago the value
last changed: a hit, a blast, a spawn or a resupply. The hook keeps the tick of the last change for each agent.
The level-1 observation turns the age into the noise on the health it gives the bot.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State


class JaxHealthMemory:
    """`changed_tick` (A): the tick each agent's health last differed from the tick before; `seen` (A): the health
    the hook compared against."""

    def trace_key(self) -> Hashable:
        return ()

    def setup(self, batch: JaxBatch) -> State:
        return {
            "changed_tick": np.zeros(batch.alive.shape, np.int32),
            "seen": np.asarray(batch.state["health"], np.float32).copy(),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key
        health = core["health"].astype(jnp.float32)
        changed = health != own["seen"]
        return core, {"changed_tick": jnp.where(changed, tick, own["changed_tick"]).astype(jnp.int32), "seen": health}
