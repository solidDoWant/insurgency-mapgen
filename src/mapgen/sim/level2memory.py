"""What level 2 keeps of the rounds from tick to tick, on the device (`mapgen.sim.jaxbatch.MemoryHook`).

The state is one flat dict of arrays with the rounds first, and every entry is there from the start with its final size
and type. The score entries count since the start of the rounds and are never set back: what a step brought is the
difference of two readings.

* ``score.taken`` and ``score.lost``: the lives that the defenders and the attackers lost, from any cause. An agent that
  a respawn put back on its feet in the tick of its death counts as dead.
* ``score.objectives``, ``score.kept`` and ``score.won``: the objectives taken, those held through their counterattack
  and the rounds won.
* ``score.member_kills``, ``score.member_lost`` and ``score.member_took``: for each agent the enemy lives that its
  gunfire took, its own lives lost, and the objectives in whose zone it stood when they fell.
* ``score.stage_tick``: the tick at which the stage of the round began.

``last.*`` holds what the score compares a tick with: the core state ahead of it."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any, Final

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import JaxCheckpointRules, JaxEngagement

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State

# The rules' `outcome` when the defenders took an objective back.
RETAKEN: Final = 2
# The core entries that the score compares a tick with.
LAST: Final = ("alive", "area_index", "counterattack", "respawns", "stage", "stages_done")
# What the score counts, for each round and for each agent.
ROUND_SCORES: Final = ("taken", "lost", "objectives", "kept", "won")
MEMBER_SCORES: Final = ("member_kills", "member_lost", "member_took")
# What the host reads of the score.
SCORE_READ: Final = tuple(f"score.{name}" for name in (*ROUND_SCORES, *MEMBER_SCORES, "stage_tick"))


def scored(own: State, core: State, *, attackers: Any, zones: Any, objectives: Any, retaken: Any, tick: Any) -> State:
    """The entries of `own` that the score changes in one tick of one round, with `core` as the tick left it.
    `attackers` marks the agents (A) of the attacking team, `zones` (S x N) the areas of each stage's objective,
    `objectives` is how many the map has, and `retaken` whether the defenders have retaken one."""
    alive, stage, done = own["last.alive"], own["last.stage"], own["last.stages_done"]
    died = alive & (~core["alive"] | (core["respawns"] > own["last.respawns"]))
    now = core["stages_done"]
    fell = jnp.maximum(now - done, 0)
    in_zone = zones[stage, own["last.area_index"]] & alive & attackers
    found = {
        "taken": (died & ~attackers).sum(),
        "lost": (died & attackers).sum(),
        "objectives": fell,
        "kept": own["last.counterattack"] & ~core["counterattack"] & ~retaken,
        "won": (now >= objectives) & (done < objectives) & (objectives > 0),
        "member_lost": died,
        "member_took": in_zone * fell,
    }
    score = {f"score.{name}": (own[f"score.{name}"] + value).astype(jnp.int32) for name, value in found.items()}
    began = jnp.where(core["stage"] != stage, tick, own["score.stage_tick"])
    return {**score, "score.stage_tick": began.astype(jnp.int32)}


class Level2Memory:
    """The hook that keeps level 2's state."""

    def trace_key(self) -> Hashable:
        return self._engage, self._rules

    def setup(self, batch: JaxBatch) -> State:
        hooks = list(batch.hooks)
        self._engage = next(i for i, h in enumerate(hooks) if isinstance(h, JaxEngagement))
        self._rules, rules = next((i, h) for i, h in enumerate(hooks) if isinstance(h, JaxCheckpointRules))
        self._attackers = jnp.asarray(np.asarray(batch.team) == batch.sim_map.attacking_team)
        self._zones = jnp.asarray(rules.zones())
        self._objectives = jnp.asarray(sum(st.objective is not None for st in batch.sim_map.stages), jnp.int32)
        rounds, agents = batch.alive.shape
        # `before` fills these ahead of the first tick.
        state: State = {f"last.{name}": np.zeros_like(np.asarray(batch.state[name])) for name in LAST}
        state |= {f"score.{name}": np.zeros(rounds, np.int32) for name in (*ROUND_SCORES, "stage_tick")}
        return state | {f"score.{name}": np.zeros((rounds, agents), np.int32) for name in MEMBER_SCORES}

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:
        return core, own

    def before(self, batch: JaxBatch, core: State, owns: list[State], *, tick: Any) -> tuple[State, list[State]]:
        at = batch.hooks.index(self)
        mine = {**owns[at], **{f"last.{name}": core[name] for name in LAST}}
        return core, [*owns[:at], mine, *owns[at + 1 :]]

    def after(self, batch: JaxBatch, core: State, owns: list[State], *, seen: State, tick: Any) -> list[State]:
        at = batch.hooks.index(self)
        score = scored(
            owns[at],
            core,
            attackers=self._attackers,
            zones=self._zones,
            objectives=self._objectives,
            retaken=owns[self._rules]["outcome"] == RETAKEN,
            tick=tick,
        )
        mine = {**owns[at], **score, "score.member_kills": owns[self._engage]["kills"]}
        return [*owns[:at], mine, *owns[at + 1 :]]


def score_reward(score: Mapping[str, Any], weights: Any) -> Any:
    """The attackers' reward for the outcomes counted in `score` (`RewardWeights`)."""
    lives = score["score.taken"] - score["score.lost"]
    return (
        weights.objective * score["score.objectives"]
        + weights.kept * score["score.kept"]
        + weights.win * score["score.won"]
        + weights.life * lives
    )


__all__ = [
    "LAST",
    "MEMBER_SCORES",
    "RETAKEN",
    "ROUND_SCORES",
    "SCORE_READ",
    "Level2Memory",
    "score_reward",
    "scored",
]
