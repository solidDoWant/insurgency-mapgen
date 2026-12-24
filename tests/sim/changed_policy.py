"""A level-1 policy with a changed observation or a changed action, which plays inside a compiled play."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mapgen.sim.level1env import Action, Observation
from mapgen.sim.level1policy import CompiledPolicy


@dataclass(frozen=True)
class _DecideChanged:
    decide: Any
    before: Callable[[Observation], Observation]
    after: Callable[[Observation, Action], Action]

    def __call__(self, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Action, Any, Any]:
        action, state, row = self.decide(inputs, state, self.before(obs), call)
        return self.after(obs, action), state, row


class Changed(CompiledPolicy):
    """`policy`, which reads what `before` makes of the observation and does what `after` makes of its action. Both are
    parts of the program: a function made anew for each environment compiles anew."""

    def __init__(
        self,
        policy: Any,
        *,
        before: Callable[[Observation], Observation] = lambda obs: obs,
        after: Callable[[Observation, Action], Action] = lambda obs, action: action,
    ) -> None:
        self.policy, self.before, self.after = policy, before, after

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        decide, inputs, state = self.policy.compiled(bots)
        return _DecideChanged(decide, self.before, self.after), inputs, state


__all__ = ["Changed"]
