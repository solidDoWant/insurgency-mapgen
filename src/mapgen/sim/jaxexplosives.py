"""Thrown grenades, launchers, blasts and smoke on the JAX core: the rules of `mapgen.sim.explosive_use`.

`JaxExplosives` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before `JaxCheckpointRules` in the hook
list, so a launcher hit on a cache counts in the same tick. With smoke on, its setup adds the clouds to the
core state (``smoke_center``, ``smoke_until``) and sets the batch's `smoke_radius`, and the batch's sight then
lets no line through a cloud. With launchers on, it publishes the area each launcher hit this tick
(``cache_hit``, -1 for none) for the checkpoint rules.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import (
    EYE_HEIGHT,
    FULL_HEALTH,
    GONE_OFF,
    LAUNCHER,
    NOTHING,
    PENDING,
    SMOKE,
    ExplosiveSettings,
    ticks,
)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State


class JaxExplosives(ExplosiveSettings):
    """The explosives hook of the JAX core; it takes the arguments of `ExplosiveSettings`."""

    def trace_key(self) -> Hashable:
        return (self.features, self.smoke_radius)

    def setup(self, batch: JaxBatch) -> State:
        rounds, agents = batch.alive.shape
        g = batch.geometry
        n = len(g.ids)
        table = self.command_table(rounds, agents, g.index)
        width = table["command_tick"].shape[1]
        f = jnp.float32
        self._enabled = jnp.asarray(self.features.enabled())
        self._fuse = jnp.asarray([ticks(s) for s in self.fuse], jnp.int32)
        self._damage, self._radius = jnp.asarray(self.damage, f), jnp.asarray(self.radius, f)
        self._centers = jnp.asarray(batch.padded(g.centers, 0, (0,)), f)
        self._blast = jnp.asarray(batch.padded(self.blast_matrices(n), False, (1, 2)))
        throw = np.unpackbits(self.tables.throw, axis=1, count=n).astype(bool)
        self._throw = jnp.asarray(batch.padded(throw, False, (0, 1)))
        packed = batch.sim_map.ray_visibility
        assert packed is not None
        sight = np.unpackbits(packed, axis=1, count=n).astype(bool)
        self._sight = jnp.asarray(batch.padded(sight, False, (0, 1)))
        self._smoke_ticks = jnp.asarray(ticks(self.smoke_seconds), jnp.int32)
        self._range = jnp.asarray(self.launcher_range, f)
        if self.features.smoke:
            batch.state["smoke_center"] = np.zeros((rounds, width, 3), dtype=np.float32)
            batch.state["smoke_until"] = np.full((rounds, width), -1, dtype=np.int32)
            batch.smoke_radius = self.smoke_radius
        if self.features.launcher:
            batch.state["cache_hit"] = np.full(rounds, -1, dtype=np.int32)
        return table

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        count, state, blast_tick = own["count"], own["command_state"], own["blast_tick"]
        alive, area, positions = core["alive"], core["area_index"], core["positions"]
        live = ~core["round_over"]
        hit = core.get("cache_hit")
        if hit is not None:
            hit = jnp.full_like(hit, -1)
        smoke_center, smoke_until = core.get("smoke_center"), core.get("smoke_until")
        kills = own["blast_kills"]
        for i in range(state.shape[0]):
            kind, agent, target = own["command_kind"][i], own["command_agent"][i], own["command_target"][i]
            due = live & (own["command_tick"][i] == tick) & (state[i] < 0)
            usable = due & self._enabled[kind] & alive[agent] & (count[agent, kind] > 0)
            thrown = kind != LAUNCHER
            used = usable & jnp.where(thrown, self._throw[area[agent], target], True)
            count = count.at[agent, kind].add(-used.astype(jnp.int32))
            distance = jnp.linalg.norm(self._centers[target] - positions[agent])
            in_reach = self._sight[area[agent], target] & (distance <= self._range)
            lands = used & jnp.where(thrown, True, in_reach)
            state = state.at[i].set(jnp.where(due, jnp.where(lands, PENDING, NOTHING), state[i]))
            blast_tick = blast_tick.at[i].set(jnp.where(lands, tick + self._fuse[kind], blast_tick[i]))

            off = live & (state[i] == PENDING) & (blast_tick[i] == tick)
            state = state.at[i].set(jnp.where(off, GONE_OFF, state[i]))
            centre = self._centers[target]
            blasts = off & (kind != SMOKE) & (self._radius[kind] > 0)
            falloff = jnp.linalg.norm(positions - centre, axis=-1) / jnp.maximum(self._radius[kind], 1.0)
            strength = self._damage[kind] * (1.0 - falloff)
            killed = blasts & self._blast[kind, target][area] & alive & (strength >= FULL_HEALTH)
            kills = kills + killed.sum().astype(jnp.int32)
            alive = alive & ~killed
            if hit is not None:
                hit = jnp.where(off & (kind == LAUNCHER), target, hit)
            if smoke_center is not None and smoke_until is not None:
                smokes = off & (kind == SMOKE)
                cloud = centre + jnp.asarray([0.0, 0.0, EYE_HEIGHT], jnp.float32)
                smoke_center = smoke_center.at[i].set(jnp.where(smokes, cloud, smoke_center[i]))
                smoke_until = smoke_until.at[i].set(jnp.where(smokes, tick + self._smoke_ticks + 1, smoke_until[i]))
        core = {**core, "alive": alive}
        if hit is not None:
            core["cache_hit"] = hit
        if smoke_center is not None and smoke_until is not None:
            core["smoke_center"], core["smoke_until"] = smoke_center, smoke_until
        own = {**own, "count": count, "command_state": state, "blast_tick": blast_tick, "blast_kills": kills}
        return core, own


__all__ = ["JaxExplosives"]
