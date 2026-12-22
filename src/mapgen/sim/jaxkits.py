"""Deals the drawn kits of `mapgen.sim.kit_table` on the JAX core.

`JaxKits` is a hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before every hook that reads a kit: the explosives, the
engagement and level 0. At the start of each new life it takes the bot's kit of that life from the table and publishes
it in the core state: ``kit_row`` (A, the row of the kit table), ``kit_guns`` (A x `MAX_GUNS` rows of the gun
catalogue, -1 for none), ``kit_explosives`` (A x the explosive kinds), ``kit_launcher``
(A, which of `launcher_flight.KIT_LAUNCHERS` a launcher of the kit is), ``kit_armour`` (A x hit groups, the damage
factors), ``kit_motion`` (A x 3, `mapgen.sim.weightmotion.curves_at` the weight of the kit), ``kit_weight`` (A, that
weight), ``night_vision_gear`` (A), ``kit_class`` (A, an index into `mapgen.sim.live_classes.names`) and
``kit_capacity`` (A x the weapon slots, what its gear lets it hold). A bot keeps its kit until its next life: between
two lives the values do not change.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weightmotion

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State
    from mapgen.sim.kit_table import KitTable


class JaxKits:
    """See the module docstring."""

    # The kits are a few rows of a table: a call of their own costs more than the work in it (`JaxBatch.step`).
    joins_next: Final = True

    def __init__(self, table: KitTable) -> None:
        self.table = table

    def setup(self, batch: JaxBatch) -> State:
        t = self.table
        shape = np.asarray(batch.state["alive"]).shape
        if t.lives.shape[:2] != shape:
            raise ValueError(f"kits for {t.lives.shape[:2]} rounds and agents, not {shape}")
        first = t.lives[:, :, 0]
        batch.state["kit_row"] = np.array(first, np.int32)
        batch.state["kit_guns"] = np.array(t.kit_guns[first], np.int32)
        batch.state["kit_explosives"] = np.array(t.explosives[first], np.int32)
        batch.state["kit_launcher"] = np.array(t.launchers[first], np.int32)
        batch.state["kit_armour"] = np.array(t.armour[first], np.float32)
        motion = np.asarray([weightmotion.curves_at(float(w)) for w in t.weights], np.float32)
        batch.state["kit_motion"] = motion[first]
        self._weight = jnp.asarray(t.weights, jnp.float32)
        batch.state["kit_weight"] = np.array(t.weights[first], np.float32)
        batch.state["night_vision_gear"] = np.array(t.night_vision[first], bool)
        self._motion, self._night_vision = jnp.asarray(motion), jnp.asarray(t.night_vision)
        batch.state["kit_class"] = np.array(t.kit_class[first], np.int32)
        self._class = jnp.asarray(t.kit_class, jnp.int32)
        batch.state["kit_capacity"] = np.array(t.capacity[first], np.int32)
        self._guns = jnp.asarray(t.kit_guns, jnp.int32)
        self._capacity = jnp.asarray(t.capacity, jnp.int32)
        self._explosives = jnp.asarray(t.explosives, jnp.int32)
        self._launchers = jnp.asarray(t.launchers, jnp.int32)
        self._armour = jnp.asarray(t.armour, jnp.float32)
        return {"rows": np.array(t.lives, np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        life = core["respawns"] % own["rows"].shape[1]
        row = jnp.take_along_axis(own["rows"], life[:, None], axis=1)[:, 0]
        core = {
            **core,
            "kit_row": row,
            "kit_guns": self._guns[row],
            "kit_explosives": self._explosives[row],
            "kit_launcher": self._launchers[row],
            "kit_armour": self._armour[row],
            "kit_motion": self._motion[row],
            "kit_weight": self._weight[row],
            "night_vision_gear": self._night_vision[row],
            "kit_class": self._class[row],
            "kit_capacity": self._capacity[row],
        }
        return core, own

    def trace_key(self) -> Hashable:
        return ("kits",)


__all__ = ["JaxKits"]
