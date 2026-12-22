"""Resupply zones with their delay on the JAX core.

A player standing in its team's resupply zone gets its health and ammunition back, and a pending kit
change applies (`docs/design/game-mechanics.md`, Resupply). The stock maps have no separate resupply
entity: a player in an enabled `ins_spawnzone` of its team resupplies there, and the generator's resupply
points are those zones too (`mapgen.build.speccheck`). So the zone of a team in a stage is its spawn zone in
that stage (`SimStage.attacker_spawn`, `SimStage.defender_spawn`).

`JaxResupply` is a JAX hook (`mapgen.sim.jaxbatch.JaxHook`). Put it before `JaxEngagement` in the hook list.
Each tick it marks who stands in its spawn zone (``in_spawn_zone``) and the live agents that resupply now in the core
state (``resupplied``). The engagement's guns read the mark (`mapgen.sim.jaxguns.gun_tick`), and so do the explosives:
a resupply gives the whole kit again, with what was thrown.

When it works (static read of `CINSPlayer::GetResupplyDelay` and `CINSPlayer::Resupply`, 0x68de40 and 0x69beb0): the
seconds since the player's last resupply must be at least the delay. The last resupply outlives a death, so the first
one of the round works at once. The delay is `RESUPPLY_DELAY`: the checkpoint cfg of the server sets
`mp_player_resupply_coop_delay_base` 15, `mp_player_resupply_coop_delay_max` 15 and
`mp_player_resupply_coop_delay_penalty` 0. But it is only `QUICK_DELAY` for the first `QUICK_COUNT` resupplies of a
life while that life (or the round) is younger than `GRACE`, or `GRACE_INITIAL` when the player has not left the spawn
zone yet. Those two are defaults that the server does not set.

What it gives: the guns with all their magazines and the explosives of the kit, and a kit change that waits. When the
core state keeps each agent's ``health``, a resupply sets it to the full health of a spawn (`FULL_HEALTH`), but only in
a life older than `HEALTH_AFTER`. It costs no supply points, and the player may move.

When a player asks for it is a model choice: while a resupply would give the player something and no enemy is in sight.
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
# The short delay (s) at the start of a life, for how many resupplies, and up to which age (s) of the life.
QUICK_DELAY: Final = 0.5
QUICK_COUNT: Final = 4
GRACE: Final = 15.0
GRACE_INITIAL: Final = 30.0
# A resupply heals only in a life that is older than this (s).
HEALTH_AFTER: Final = 60.0
# The tick of the last resupply of a player that had none: long before the round.
_NEVER: Final = -(10**6)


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
    """The resupply hook: `delay` seconds between two refreshes of one agent, after the quick ones of a new life. An
    agent asks for one while it misses health (when a resupply heals it), an explosive of its kit or as many rounds as a
    magazine holds, or while a kit change waits (``kit_next``), and only while it sees no enemy: a refresh makes its gun
    rack again, so an agent that waits in its zone with a full kit is left alone. It goes after the explosives hook.
    `who` says for each agent whether it can resupply (default: all): the game's own bots never do, because only a
    client command calls it."""

    def __init__(self, delay: float = RESUPPLY_DELAY, *, who: Sequence[bool] | None = None) -> None:
        if not delay > 0:
            raise ValueError(f"the resupply delay must be positive, not {delay}")
        self.delay = delay
        self.who = who

    def trace_key(self) -> Hashable:
        # The zones, the delay and who resupplies are loop inputs.
        return ()

    def setup(self, batch: JaxBatch) -> State:
        self._zone, self._side = spawn_zone_table(batch)
        self._delay_ticks = jnp.asarray(max(1, round(self.delay / TICK)), jnp.int32)
        rounds, agents = batch.alive.shape
        self._who = jnp.ones(agents, bool) if self.who is None else jnp.asarray(self.who, bool)
        batch.state["resupplied"] = np.zeros((rounds, agents), dtype=bool)
        batch.state["in_spawn_zone"] = np.zeros((rounds, agents), dtype=bool)
        # Each round reads its own row of the full kits.
        full = {"full": np.array(batch.state["explosive_count"])} if "explosive_count" in batch.state else {}
        return {
            # When the next resupply works, for the bots that read it; `last_tick` and the rest are the player's timers.
            "next_tick": np.zeros((rounds, agents), dtype=np.int32),
            "last_tick": np.full((rounds, agents), _NEVER, dtype=np.int32),
            "born_tick": np.zeros((rounds, agents), dtype=np.int32),
            "count": np.zeros((rounds, agents), dtype=np.int32),
            "left_spawn": np.zeros((rounds, agents), dtype=bool),
            **full,
        }

    def _missing(self, core: State, own: State, old: Any) -> Any:
        """Which agents a resupply would give something; `old`: their life is old enough for the health."""
        missing = jnp.zeros(core["alive"].shape, bool)
        if "full" in own:
            held, full = core["explosive_count"], own["full"]
            if "kit_explosives" in core:
                # A drawn kit: every life has its own.
                full = core["kit_explosives"][:, : held.shape[-1]]
            missing = missing | (held < full).any(axis=-1)
        if "kit_used" in core:
            missing = missing | core["kit_used"]
        if "kit_next" in core:
            # Another kit waits for the player.
            missing = missing | (core["kit_next"] >= 0)
        if "health" in core:
            missing = missing | (old & (core["health"] < FULL_HEALTH))
        return missing

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        inside = in_own_spawn_zone(self._zone, self._side, core)
        born = jnp.asarray(core.get("respawned", jnp.zeros(inside.shape, bool)))
        born_tick, count = jnp.where(born, tick, own["born_tick"]), jnp.where(born, 0, own["count"])
        left = jnp.where(born, False, own["left_spawn"]) | (core["alive"] & ~inside)
        age = (tick - born_tick) * TICK
        quick = (count < QUICK_COUNT) & ((age < GRACE) | (~left & (age <= GRACE_INITIAL)))
        delay = jnp.where(quick, round(QUICK_DELAY / TICK), self._delay_ticks)
        next_tick = own["last_tick"] + delay
        live = core["alive"] & ~core["round_over"]
        old = age > HEALTH_AFTER
        calm = ~sight.any(axis=-1)
        if "kit_next" in core:
            # The guns of the first kit come at the start of the round, whoever is in sight.
            calm = calm | ((core["kit_next"] >= 0) & (tick <= 1))
        now = live & self._who & inside & (tick >= next_tick) & self._missing(core, own, old) & calm
        core = {**core, "resupplied": now, "in_spawn_zone": inside}
        if "health" in core:
            core["health"] = jnp.where(now & old, jnp.asarray(FULL_HEALTH, core["health"].dtype), core["health"])
        return core, {
            **own,
            "next_tick": jnp.where(now, tick + delay, next_tick).astype(jnp.int32),
            "last_tick": jnp.where(now, tick, own["last_tick"]).astype(jnp.int32),
            "born_tick": born_tick.astype(jnp.int32),
            "count": (count + now).astype(jnp.int32),
            "left_spawn": left,
        }


__all__ = [
    "GRACE",
    "GRACE_INITIAL",
    "HEALTH_AFTER",
    "QUICK_COUNT",
    "QUICK_DELAY",
    "RESUPPLY_DELAY",
    "JaxResupply",
    "friendly_factor",
    "in_own_spawn_zone",
    "spawn_zone_table",
]
