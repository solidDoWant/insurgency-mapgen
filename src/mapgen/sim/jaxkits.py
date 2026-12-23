"""Deals the drawn kits of `mapgen.sim.kit_table` on the JAX core.

`JaxKits` is a hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before every hook that reads a kit: the explosives, the
engagement and level 0. At the start of each new life it takes the bot's kit of that life from the table and publishes
it in the core state: ``kit_row`` (A, the row of the kit table), ``kit_guns`` (A x `LIST_PLACES` rows of the gun
catalogue, -1 for none), ``kit_explosives`` (A x the explosive kinds), ``kit_launcher``
(A, which of `launcher_flight.KIT_LAUNCHERS` a launcher of the kit is), ``kit_armour`` (A x hit groups, the damage
factors), ``kit_motion`` (A x 3, `mapgen.sim.weightmotion.curves_at` the weight of the kit), ``kit_weight`` (A, that
weight), ``night_vision_gear`` (A), ``kit_class`` (A, an index into `mapgen.sim.live_classes.names`) and
``kit_capacity`` (A x the weapon slots, what its gear lets it hold). A bot keeps its kit until its next life: between
two lives the values do not change.

With `changes` a model can choose kits. Its choice goes into the rows of all the bot's lives, as a player keeps its kit
until it takes another one, and into ``kit_next`` (A) of the core state: the row of the kit that waits for the bot, -1
for none. The bot wears it at its next spawn, or at a resupply before that (`JaxKitChange`, right after
`mapgen.sim.jaxresupply.JaxResupply`). `refill` takes a table with new rows.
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

    def __init__(self, table: KitTable, *, changes: bool = False) -> None:
        self.table, self.changes = table, changes

    def refill(self, table: KitTable) -> None:
        """Plays `table`, which holds the rows of the old one and more kits."""
        self.table = table
        self._load(table)

    def _load(self, t: KitTable) -> np.ndarray[Any, Any]:
        """The device tables. Returns the speed curves of each kit."""
        for w in {float(w) for w in t.weights} - set(self._curves):
            self._curves[w] = np.asarray(weightmotion.curves_at(w), np.float32)
        motion = np.stack([self._curves[float(w)] for w in t.weights])
        self._motion, self._night_vision = jnp.asarray(motion), jnp.asarray(t.night_vision)
        self._guns = jnp.asarray(t.kit_guns, jnp.int32)
        self._capacity = jnp.asarray(t.capacity, jnp.int32)
        self._explosives = jnp.asarray(t.explosives, jnp.int32)
        self._launchers = jnp.asarray(t.launchers, jnp.int32)
        self._impact_frags = jnp.asarray(t.impact_frags, jnp.int32)
        self._armour = jnp.asarray(t.armour, jnp.float32)
        self._weight = jnp.asarray(t.weights, jnp.float32)
        self._class = jnp.asarray(t.kit_class, jnp.int32)
        return motion

    def worn(self, core: State, row: Any) -> State:
        """The core with the kit `row` of each bot."""
        return {
            **core,
            "kit_row": row,
            "kit_guns": self._guns[row],
            "kit_explosives": self._explosives[row],
            "kit_launcher": self._launchers[row],
            "kit_impact_frags": self._impact_frags[row],
            "kit_armour": self._armour[row],
            "kit_motion": self._motion[row],
            "kit_weight": self._weight[row],
            "night_vision_gear": self._night_vision[row],
            "kit_class": self._class[row],
            "kit_capacity": self._capacity[row],
        }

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
        batch.state["kit_impact_frags"] = np.array(t.impact_frags[first], np.int32)
        batch.state["kit_armour"] = np.array(t.armour[first], np.float32)
        self._curves: dict[float, Any] = {}
        batch.state["kit_motion"] = self._load(t)[first]
        batch.state["kit_weight"] = np.array(t.weights[first], np.float32)
        batch.state["night_vision_gear"] = np.array(t.night_vision[first], bool)
        batch.state["kit_class"] = np.array(t.kit_class[first], np.int32)
        batch.state["kit_capacity"] = np.array(t.capacity[first], np.int32)
        if self.changes:
            batch.state["kit_next"] = np.full(shape, -1, np.int32)
        return {"rows": np.array(t.lives, np.int32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        life = core["respawns"] % own["rows"].shape[1]
        row = jnp.take_along_axis(own["rows"], life[:, None], axis=1)[:, 0]
        if self.changes:
            # Only a new life changes the kit here, so a kit taken at a resupply stays until the next one.
            row = jnp.where(core["respawned"], row, core["kit_row"])
            core = {**core, "kit_next": jnp.where(core["respawned"], -1, core["kit_next"])}
        return self.worn(core, row), own

    def trace_key(self) -> Hashable:
        return ("kits", self.changes)


class JaxKitChange:
    """The kit that waits for a bot goes on when it resupplies. Put it right after the resupply hook, before the
    engagement, which deals the guns of the kit in the same tick."""

    joins_next: Final = True

    def __init__(self, kits: JaxKits) -> None:
        self.kits = kits

    def setup(self, batch: JaxBatch) -> State:
        if "kit_next" not in batch.state or "resupplied" not in batch.state:
            raise ValueError("a change of kit needs JaxKits with changes and JaxResupply before it")
        return {}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        now = core["resupplied"] & (core["kit_next"] >= 0)
        core = self.kits.worn(core, jnp.where(now, core["kit_next"], core["kit_row"]))
        held = core["explosive_count"]
        full = core["kit_explosives"][:, : held.shape[-1]].astype(held.dtype)
        return {
            **core,
            "kit_next": jnp.where(now, -1, core["kit_next"]),
            "explosive_count": jnp.where(now[:, None], full, held),
        }, own

    def trace_key(self) -> Hashable:
        return ("kit change",)


__all__ = ["JaxKitChange", "JaxKits"]
