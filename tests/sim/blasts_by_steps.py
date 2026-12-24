"""The blast diagnosis of level 1 (`mapgen.sim.level1blast`) over an environment that a test steps by hand."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from mapgen.sim import level1blast
from mapgen.sim.jaxbatch import as_held
from mapgen.sim.level1blast import BlastTally
from mapgen.sim.level1env import Level1Env


class BlastSteps:
    """Follows `env` for the bots of `team` from now on. With `calls` off no call of a teammate counts."""

    def __init__(self, env: Level1Env, team: int, *, calls: bool = True) -> None:
        self.env, self.calls = env, calls
        self.rules, self.tables = level1blast.rules_of(env), level1blast.tables_of(env, team)
        rounds, agents = np.shape(as_held(env.batch.state, "alive"))
        self.watch = level1blast.started(rounds, agents, env._grenade_hook()[1]["command_kind"].shape[1])
        self._did: list[Any] = []

    def decide(self) -> None:
        env = self.env
        memory = dict(env.remembers)
        if not self.calls:
            memory["past.sees_grenade"] = np.zeros_like(memory["past.sees_grenade"])
        self.watch = level1blast.decide(
            self.rules,
            self.tables,
            self.watch,
            memory=memory,
            core=env._core_heard(),
            own=env._own_explosives(),
            who=env._onlookers(),
            tick=int(env.batch.tick),
        )
        self._did.append(self.watch.did)

    def after_tick(self) -> None:
        own = self.env._grenade_hook()[1]
        held = {name: as_held(own, name) for name in ("command_damage", "command_agent")}
        self.watch = level1blast.after_tick(self.rules, self.tables, self.watch, held)
        self._did[-1] = self.watch.did

    def report(self) -> dict[str, float | int | None]:
        tally = BlastTally()
        for did in self._did:
            tally.add(jax.device_get(did))
        return tally.report()


def follow(env: Level1Env, team: int, *, calls: bool = True) -> BlastSteps:
    """`BlastSteps` that every `Level1Env.step` of `env` feeds from now on."""
    steps = BlastSteps(env, team, calls=calls)
    start, end = env.start_step, env.tick_end

    def start_step(*args: Any) -> Any:
        begun = start(*args)
        steps.decide()
        return begun

    def tick_end(*args: Any) -> None:
        steps.after_tick()
        end(*args)

    env.start_step, env.tick_end = start_step, tick_end  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]
    return steps


__all__ = ["BlastSteps", "follow"]
