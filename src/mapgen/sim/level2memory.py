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

``last.*`` holds what the score compares a tick with: the core state ahead of it.
What the bots report is in ``side.TEAM.*``, ``report.TEAM.*`` and ``kit.*`` (`mapgen.sim.level2reports`)."""

from __future__ import annotations

import functools
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import JaxCheckpointRules, JaxEngagement, device_tree
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level2reports import (
    Delivered,
    KitClasses,
    Reporters,
    deadline_ticks,
    delivered,
    empty_reports,
    loss_draws,
    recorded,
    ticks_back,
)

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


@dataclass(frozen=True)
class Commanded:
    """What `Level2Memory` has to know of the environment: the commanded teams, the attackers first, and how their bots
    report."""

    teams: tuple[int, ...]
    seed: int
    report_delay: float
    longest_delay: float  # the longest delay of any environment that plays beside this one
    report_drop: float
    history: float  # seconds after which a commander forgets where an enemy was seen
    utility_deadline: float
    throws: bool  # whether the stage has a kind of explosive
    sounds: bool
    kits: KitClasses
    armour: np.ndarray[Any, Any] | None  # R x A: the armour class of each agent without drawn kits


class Level2Memory:
    """The hook that keeps level 2's state."""

    def __init__(self, commanded: Commanded) -> None:
        self.commanded = commanded
        self.put_kits(commanded.kits)

    def trace_key(self) -> Hashable:
        return self._engage, self._rules, self._who

    def setup(self, batch: JaxBatch) -> State:
        hooks = list(batch.hooks)
        self._engage = next(i for i, h in enumerate(hooks) if isinstance(h, JaxEngagement))
        self._rules, rules = next((i, h) for i, h in enumerate(hooks) if isinstance(h, JaxCheckpointRules))
        self._attackers = jnp.asarray(np.asarray(batch.team) == batch.sim_map.attacking_team)
        self._zones = jnp.asarray(rules.zones())
        self._objectives = jnp.asarray(sum(st.objective is not None for st in batch.sim_map.stages), jnp.int32)
        rounds, agents = batch.alive.shape
        told = self.commanded
        explosives = next((i for i, h in enumerate(hooks) if isinstance(h, JaxExplosives)), None)
        in_time, late = deadline_ticks(told.utility_deadline)
        self._who = Reporters(
            teams=tuple((t, tuple(np.flatnonzero(batch.team == t).tolist())) for t in told.teams),
            agents=tuple(np.asarray(batch.team).tolist()),
            # The slot of the oldest tick that a report tells of, and at least those of the last second (`event_ticks`).
            slots=max(ticks_back(max(told.longest_delay, told.report_delay)), 10) + 1,
            explosives=explosives if told.throws else None,
            engagement=self._engage,
            sounds=told.sounds,
            utility_in_time=in_time,
            utility_late=late,
        )
        self._ids = jnp.asarray(np.asarray(batch.geometry.ids), jnp.int32)
        draws = loss_draws(
            self._who,
            rounds,
            batch.limit_ticks,
            seed=told.seed,
            delay=told.report_delay,
            drop=told.report_drop,
            memory=told.history,
        )
        reports = empty_reports(self._who, rounds, told.armour) | draws
        # `before` fills these ahead of the first tick.
        state: State = {f"last.{name}": np.zeros_like(np.asarray(batch.state[name])) for name in LAST}
        state |= {f"score.{name}": np.zeros(rounds, np.int32) for name in (*ROUND_SCORES, "stage_tick")}
        state |= {f"score.{name}": np.zeros((rounds, agents), np.int32) for name in MEMBER_SCORES}
        return state | reports

    def put_kits(self, kits: KitClasses) -> None:
        """Take the classes of a kit table with new kits."""
        self._kits = jax.tree.map(jnp.asarray, kits)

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
        reports = recorded(self._who, self._ids, self._kits, owns[at], core, owns, seen["sight"], tick)
        mine = {**owns[at], **score, "score.member_kills": owns[self._engage]["kills"], **reports}
        return [*owns[:at], mine, *owns[at + 1 :]]

    def record_now(self, batch: JaxBatch) -> None:
        """Take the reports of the tick at which `batch` stands: at the start no tick has been played yet."""
        at = batch.hooks.index(self)
        sight = np.zeros((*batch.alive.shape, batch.alive.shape[1]), bool) if batch.sight is None else batch.sight
        read = {i for i in (0, self._who.explosives, self._engage) if i is not None}
        owns = {i: device_tree(batch.hook_state[i]) for i in sorted(read)}
        own = device_tree(batch.hook_state[at])
        core = {name: value for name, value in device_tree(batch.state).items() if name in _RECORDED}
        new = _recorded_jit(self._who, self._ids, self._kits, own, core, owns, jnp.asarray(sight), batch.tick)
        batch.hook_state[at].update(new)

    def delivered(self, batch: JaxBatch, team: int, decision: int) -> Delivered:
        """What the commander of `team` gets of its bots at its `decision`-th decision, for every round."""
        own = batch.hook_state[batch.hooks.index(self)]
        prefixes = tuple(f"{name}.{team}." for name in ("report", "side", "draw2"))
        mine = {name: value for name, value in device_tree(own).items() if name.startswith(prefixes)}
        found, new = _delivered_jit(mine, team, batch.tick, decision)
        own.update(new)
        return found


# What `recorded` reads of the core state.
_RECORDED: Final = frozenset(
    ("alive", "area_index", "kit_row", "night_vision_gear", "positions", "respawns", "resupplied")
)


@functools.partial(jax.jit, static_argnums=0)
def _recorded_jit(  # noqa: PLR0917 - the arguments of `recorded`
    who: Reporters, ids: Any, kits: KitClasses, own: State, core: State, owns: Any, sight: Any, tick: Any
) -> State:
    each = jax.vmap(functools.partial(recorded, who, ids, kits), in_axes=(0, 0, 0, 0, None))
    new: State = each(own, core, owns, sight, tick)
    return new


@functools.partial(jax.jit, static_argnums=1)
def _delivered_jit(own: State, team: int, tick: Any, decision: Any) -> tuple[Delivered, State]:
    each = jax.vmap(delivered, in_axes=(0, None, None, None))
    found: tuple[Delivered, State] = each(own, team, tick, decision)
    return found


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
    "Commanded",
    "Level2Memory",
    "score_reward",
    "scored",
]
