"""The areas round the spawns where the other team cannot fire (`ins_blockzone`), on the JAX core.

A spawn zone of the game names block zones (key ``blockzone``). They go on and off with it (`CINSSpawnZone::Enable` and
`Disable`), and each belongs to a team. A living player of the other team that touches one is told so ("restricted
area", `CINSPlayer::SetRestricted`), and after `GameSettings.restricted_area_time` seconds its weapon goes down
(`CINSPlayer::PlayerWeaponPostThink`): it begins no attack, with a gun, a knife, a grenade or a charge, until it is out
(`CINSWeapon::CanAttack`). The rule asks for the team only, so it holds for both teams, bots and humans alike.

A counterattack before the last objective has a rule of its own: at its start the block zones of a third stage go on,
and at its end off (`CINSRules_Checkpoint::CounterWaveStarted` and `CounterWaveFinished` call
`CINSRules::ToggleBlockzone`).
That stage is counted from the end: of N stages it is N - 1 - the one just captured. All of this is a static read of
the server library.

An agent is in a block zone while the middle of its body, over the centre of its nav area, is.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from mapgen.sim.spawnplaces import counterattack_spawn
from mapgen.sim.spawnpoints import FacingZone, ZoneBlock

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mapgen.sim.jaxbatch import JaxBatch, State
    from mapgen.sim.map import SimStage, SimZone

_SLACK = 1e-3
# The three times of a stage: its assault, the counterattack for its objective, and its assault after a counterattack
# for the objective before it.
PHASES = 3


def _blocks(*zones: SimZone | None) -> set[ZoneBlock]:
    return {block for zone in zones if isinstance(zone, FacingZone) for block in zone.blocks}


def active_blocks(stages: Sequence[SimStage], index: int, phase: int) -> set[ZoneBlock]:
    """The block zones that are on in the stage `index`, by `PHASES`."""

    def of(k: int) -> set[ZoneBlock]:
        return _blocks(stages[k].attacker_spawn, stages[k].defender_spawn)

    last = len(stages) - 1
    here = stages[index]
    if phase == 0:
        return of(index)
    if phase == 1:
        on = _blocks(here.attacker_spawn, counterattack_spawn(stages, index))
        return on if index == last else on | of(last - index)
    # The defenders' zone went on as the counterattack began, the attackers' goes on after the third stage's went off.
    went = of(last - (index - 1)) if index > 0 else set()
    return (_blocks(here.defender_spawn) - went) | _blocks(here.attacker_spawn)


def restricted_table(batch: JaxBatch) -> Any:
    """Whether an area is closed to an agent's team: stages x phases x teams x areas, for the teams in order."""
    g, stages = batch.geometry, batch.sim_map.stages
    teams = sorted({int(t) for t in batch.team})
    closed = np.zeros((max(1, len(stages)), PHASES, len(teams), len(g.ids)), dtype=bool)
    for i in range(len(stages)):
        for phase in range(PHASES):
            for block in active_blocks(stages, i, phase):
                rows = [g.index[a] for a in block.areas if a in g.index]
                for k, team in enumerate(teams):
                    if team != block.team:
                        closed[i, phase, k, rows] = True
    return jnp.asarray(batch.padded(closed, False, (3,)))


class JaxRestrictedArea:
    """Counts how long each agent has been in a block zone of the other team. It shows that as a share of the time until
    the weapon goes down (``restricted``: 0 outside, 1 with the weapon down), which the game tells the player, and says
    whose weapon is down (``weapon_locked``). It goes after the hooks that fire, throw and bring the dead back, so
    what it says holds in the next tick."""

    def __init__(self, settings: GameSettings = ROUND_SERVER) -> None:
        self.settings = settings

    def trace_key(self) -> Hashable:
        # The areas and the time are loop inputs.
        return ()

    def setup(self, batch: JaxBatch) -> State:
        teams = sorted({int(t) for t in batch.team})
        self._closed = restricted_table(batch)
        self._side = jnp.asarray([teams.index(int(t)) for t in batch.team], jnp.int32)
        self._limit = jnp.float32(self.settings.restricted_area_time)
        shape = batch.alive.shape
        batch.state["restricted"] = np.zeros(shape, np.float32)
        batch.state["weapon_locked"] = np.zeros(shape, bool)
        # The last stage that had a counterattack, and the seconds in the area with the tick in which an agent came in.
        return {"countered": np.full(shape[0], -2, np.int32), "seconds": np.zeros(shape, np.float32)}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        del batch, sight, key, tick
        stage = core.get("stage", jnp.int32(0))
        counter = jnp.asarray(core.get("counterattack", False))
        after = own["countered"] == stage - 1
        phase = jnp.where(counter, 1, jnp.where(after, 2, 0))
        closed = self._closed[jnp.clip(stage, 0, self._closed.shape[0] - 1), phase, self._side, core["area_index"]]
        inside = closed & core["alive"] & ~core["round_over"]
        born = jnp.asarray(core.get("respawned", False))
        since = jnp.where(inside, jnp.where(born, 0.0, own["seconds"]) + TICK, 0.0).astype(jnp.float32)
        locked = inside & (since >= self._limit - _SLACK)
        share = jnp.where(locked, 1.0, since / jnp.maximum(self._limit, TICK)).astype(jnp.float32)
        countered = jnp.where(counter, stage, own["countered"]).astype(jnp.int32)
        return {**core, "restricted": share, "weapon_locked": locked}, {"countered": countered, "seconds": since}


__all__ = ["JaxRestrictedArea", "active_blocks", "restricted_table"]
