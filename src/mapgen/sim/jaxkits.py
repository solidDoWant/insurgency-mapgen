"""Deals the drawn kits of `mapgen.sim.kit_table` on the JAX core.

`JaxKits` is a hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before every hook that reads a kit: the explosives, the
engagement and level 0. At the start of each new life it takes the bot's kit of that life from the table and publishes
it in the core state: ``kit_row`` (A, the row of the kit table), ``kit_guns`` (A x `LIST_PLACES` rows of the gun
catalogue, -1 for none), ``kit_explosives`` (A x the explosive kinds), ``kit_launcher``
(A, which of `launcher_flight.KIT_LAUNCHERS` a launcher of the kit is), ``kit_under`` (A x 3: `kit_table.KitTable.under`), ``kit_armour`` (A x hit groups, the damage
factors), ``kit_motion`` (A x 3, `mapgen.sim.weightmotion.curves_at` the weight of the kit), ``kit_weight`` (A, that
weight), ``night_vision_gear`` (A), ``kit_class`` (A, an index into `mapgen.sim.live_classes.names`) and
``kit_capacity`` (A x the weapon slots, what its gear lets it hold). A bot keeps its kit until its next life: between
two lives the values do not change.

With `changes` a model can choose kits, and then ``kit_row`` says the drawn kit of the life whatever the bot wears.
Each bot's kit is state of its own: what it wears (the entries above, ``kit_block``, the block that its commander
reads, and ``kit_armour_class``, what its kit report tells), what was chosen for it (the same entries with the prefix
``chosen_``, and ``kit_chosen``) and ``kit_next``, 0 while a chosen kit waits for the bot and -1 otherwise. A choice
goes into the ``chosen_`` entries (`mapgen.sim.level2commanders.kit_apply`), as a player keeps its kit until it takes
another one. The bot wears it at its next spawn, or at a resupply before that (`JaxKitChange`, right after
`mapgen.sim.jaxresupply.JaxResupply`).

The hook's own state then also holds what its side's commander keeps of the choices: ``choice_class`` (A, a class of
the shop, -1 before the first choice), ``choice_dead`` (the dead bot has its next kit) and ``choice_sent`` (the bot is
on its way to a resupply that it has a kit for).
"""

from __future__ import annotations

import functools
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats, weightmotion

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State
    from mapgen.sim.kit_table import KitTable


# The entries of the core state that are the kit of a bot, by the field of `mapgen.sim.kit_device.Worn`.
ENTRIES: Final = {
    "guns": "kit_guns",
    "explosives": "kit_explosives",
    "launcher": "kit_launcher",
    "under": "kit_under",
    "items": "kit_items",
    "armour": "kit_armour",
    "armour_class": "kit_armour_class",
    "weight": "kit_weight",
    "motion": "kit_motion",
    "night_vision": "night_vision_gear",
    "klass": "kit_class",
    "capacity": "kit_capacity",
    "block": "kit_block",
}
CHOSEN: Final = "chosen_"


def where(mask: Any, a: Any, b: Any) -> Any:
    """`jnp.where` with a mask over the first axes of `a` and `b`."""
    return jnp.where(mask.reshape(mask.shape + (1,) * (jnp.ndim(a) - mask.ndim)), a, b)


@functools.lru_cache(maxsize=4096)
def _curves(weight: float) -> np.ndarray[Any, Any]:
    return np.asarray(weightmotion.curves_at(weight), np.float32)


class JaxKits:
    """See the module docstring."""

    # The kits are a few rows of a table: a call of their own costs more than the work in it (`JaxBatch.step`).
    joins_next: Final = True

    def __init__(
        self,
        table: KitTable,
        *,
        changes: bool = False,
        blocks: np.ndarray[Any, Any] | None = None,
        armour_classes: np.ndarray[Any, Any] | None = None,
    ) -> None:
        """With `changes`, `armour_classes` (K) and `blocks` (K x `weapon_stats.KIT_WIDTH`, zeros when the commander
        reads no kit) tell of the drawn kits of `table`."""
        self.table, self.changes = table, changes
        if changes:
            if armour_classes is None:
                raise ValueError("kits that change need the armour class of each drawn kit")
            if blocks is None:
                blocks = np.zeros((len(table.kit_guns), weapon_stats.KIT_WIDTH), np.float32)
            self._blocks = jnp.asarray(blocks, jnp.float32)
            self._armour_classes = jnp.asarray(armour_classes, jnp.int32)

    def refill(self, table: KitTable) -> None:
        """Plays `table`, which holds the rows of the old one and more kits."""
        self.table = table
        self._load(table)

    def _load(self, t: KitTable) -> np.ndarray[Any, Any]:
        """The device tables. Returns the speed curves of each kit."""
        weights, at = np.unique(t.weights, return_inverse=True)
        motion = np.stack([_curves(float(w)) for w in weights])[at.reshape(-1)]
        self._motion, self._night_vision = jnp.asarray(motion), jnp.asarray(t.night_vision)
        self._guns = jnp.asarray(t.kit_guns, jnp.int32)
        self._capacity = jnp.asarray(t.capacity, jnp.int32)
        self._explosives = jnp.asarray(t.explosives, jnp.int32)
        self._launchers = jnp.asarray(t.launchers, jnp.int32)
        self._under = jnp.asarray(t.under, jnp.int32)
        self._items = jnp.asarray(t.items, jnp.int32)
        self._armour = jnp.asarray(t.armour, jnp.float32)
        self._weight = jnp.asarray(t.weights, jnp.float32)
        self._class = jnp.asarray(t.kit_class, jnp.int32)
        return motion

    def worn(self, core: State, row: Any) -> State:
        """The core with the drawn kit `row` of each bot."""
        more = {}
        if self.changes:
            more = {"kit_block": self._blocks[row], "kit_armour_class": self._armour_classes[row]}
        return {
            **core,
            **more,
            "kit_row": row,
            "kit_guns": self._guns[row],
            "kit_explosives": self._explosives[row],
            "kit_launcher": self._launchers[row],
            "kit_under": self._under[row],
            "kit_items": self._items[row],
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
        batch.state["kit_under"] = np.array(t.under[first], np.int32)
        batch.state["kit_items"] = np.array(t.items[first], np.int32)
        batch.state["kit_armour"] = np.array(t.armour[first], np.float32)
        batch.state["kit_motion"] = self._load(t)[first]
        batch.state["kit_weight"] = np.array(t.weights[first], np.float32)
        batch.state["night_vision_gear"] = np.array(t.night_vision[first], bool)
        batch.state["kit_class"] = np.array(t.kit_class[first], np.int32)
        batch.state["kit_capacity"] = np.array(t.capacity[first], np.int32)
        own = {"rows": np.array(t.lives, np.int32)}
        if not self.changes:
            return own
        batch.state["kit_block"] = np.array(self._blocks, np.float32)[first]
        batch.state["kit_armour_class"] = np.array(self._armour_classes, np.int32)[first]
        for name in ENTRIES.values():
            batch.state[CHOSEN + name] = np.zeros_like(batch.state[name])
        batch.state["kit_chosen"] = np.zeros(shape, bool)
        batch.state["kit_next"] = np.full(shape, -1, np.int32)
        return own | {
            "choice_class": np.full(shape, -1, np.int32),
            "choice_dead": np.zeros(shape, bool),
            "choice_sent": np.zeros(shape, bool),
        }

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        life = core["respawns"] % own["rows"].shape[1]
        row = jnp.take_along_axis(own["rows"], life[:, None], axis=1)[:, 0]
        if not self.changes:
            return self.worn(core, row), own
        # Only a new life changes the kit here, so a kit taken at a resupply stays until the next one.
        born, chosen = core["respawned"], core["kit_chosen"]
        drawn = self.worn({}, row)
        new = {**core, "kit_row": row}
        for name in ENTRIES.values():
            new[name] = where(born, where(chosen, core[CHOSEN + name], drawn[name]), core[name])
        new["kit_next"] = jnp.where(born, -1, core["kit_next"])
        return new, own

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
        core = {**core, **{name: where(now, core[CHOSEN + name], core[name]) for name in ENTRIES.values()}}
        held = core["explosive_count"]
        full = core["kit_explosives"][:, : held.shape[-1]].astype(held.dtype)
        return {
            **core,
            "kit_next": jnp.where(now, -1, core["kit_next"]),
            "explosive_count": jnp.where(now[:, None], full, held),
        }, own

    def trace_key(self) -> Hashable:
        return ("kit change",)


__all__ = ["CHOSEN", "ENTRIES", "JaxKitChange", "JaxKits", "where"]
